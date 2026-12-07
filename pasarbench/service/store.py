"""
The commerce world in SQL, and how a tool call reads and changes it.

The benchmark's tools (pasarbench/tools.py) are pure functions over an
in-memory world, and they are what the benchmark scores. The service runs
those same functions: each tool call takes one customer's slice of the world
into a `pasarbench.db.Database` -- read from the database, or the one kept
from her last call when her world has not changed since (Slices) -- runs the
tool on a copy of it, and writes the rows it changed back -- in one short
transaction, never across a model call -- with the conversation's record of
the call (the tool's message, the audit rows) in the same transaction, so a
call is either done and recorded, or neither.

    read tool   one snapshot of the slice (REPEATABLE READ on PostgreSQL), no lock;
                on PostgreSQL, since v85, no transaction: the slice kept, or
                read in one statement (one statement, one snapshot), the tool
                run, and the call recorded by one statement that writes only
                while the customer's write_seq is still the one the slice was
                read at -- else the call runs again, on her world as it is now
    write tool  the customer's row locked first (SELECT ... FOR UPDATE on
                PostgreSQL; on SQLite every writing transaction begins
                IMMEDIATE and holds the database), the slice as of the write
                sequence the lock found, the tool run, each changed row updated
                only if its version is still the one read (else the call runs
                again, on what is there now), each new row inserted, the
                customer's write sequence advanced; on PostgreSQL, since v86,
                no transaction: the tool run on the slice as a read's is, its
                ids drawn while her write_seq is still the slice's, and its
                change written with its record by one statement
                (batched.WRITE) that locks her row first and writes only if
                her write_seq is still that -- else the call runs again, then
                in the transaction above, which is also where a change the
                store refuses is recorded as refused; the slice it leaves kept

Two conversations of one customer therefore write one at a time, and two
customers never wait for each other. A new row's id comes from the tenant's
sequence on PostgreSQL, taken without a lock held to commit (v79; before it, a
counter row that every creating write of the tenant waited on -- docs/SERVICE.md
measures both); on SQLite, which has one writer anyway, from a counter row.

The lock and the version check guard different things: the version check
catches a read-modify-write of one row gone stale; only the lock stops two
inserts that each read the same balance (two refunds, each under the order's
total) -- tests/test_service.py races both on PostgreSQL.

A slice is the customer's own rows: another customer's order does not exist
for the tools, whatever the model asks -- authorization in the data layer, not
in the prompt. The catalog -- products, sellers, livestream claims -- is public
and loaded as asked for, through a per-process cache (no tool writes it).

Two invariants the platform keeps whatever the model decides: what goes back
for an order (refunds and store credit in its currency) never passes what was
paid for it (`strict_money`), and a new row names only the customer's own
orders. A call that would break either is refused, logged as a refused
attempt as the tools log their own refusals, and nothing is written.
"""

from __future__ import annotations

import copy
import hashlib
import json
import logging
import math
import os
import random
import re
import socket
import sqlite3
import threading
import time
import weakref
from collections import OrderedDict
from contextlib import contextmanager
from fractions import Fraction
from dataclasses import dataclass, field
from typing import Any, Callable, Iterator

from sqlalchemy import (Connection, Engine, bindparam, create_engine, delete, event, func, insert,
                        literal_column, select, text, true, update)
from sqlalchemy.dialects.postgresql import aggregate_order_by
from sqlalchemy.exc import DataError, IntegrityError, OperationalError
from sqlalchemy.exc import TimeoutError as PoolTimeout
from sqlalchemy.pool import QueuePool

from ..db import CURRENCY_EXPONENT, SGD_RATE, Action, Database, fmt_money, seed
from ..tools import CHECKS, TOOLS, WRITE_TOOLS
from ..tools import call as tool_call
from . import schema as S
from .batched import WRITE_INSERTS, WRITE_UPDATES

# The currencies the tools take, from their own schema.
CURRENCIES = tuple(TOOLS["issue_store_credit"]["schema"]["function"]["parameters"]
                   ["properties"]["currency"]["enum"])

# The tables a customer's slice holds; the catalog is loaded as the tools ask.
CATALOG = ("products", "sellers", "livestream_claims")
VERSIONED = {"users", "orders", "order_items", "payments"}


class StoreError(Exception):
    """A tool call the store cannot carry out as asked."""


class Conflict(StoreError):
    """A row changed between this call's read and its write: nothing was
    written, and the call is run again on what is there now."""


# ---------------------------------------------------------------------------
# Engines
# ---------------------------------------------------------------------------

def storable(x: Any) -> Any:
    """x as a database keeps it, on either: a float that is not a number (inf,
    -inf, nan) as its name -- JSON has none, though 1e400 parses as one, and
    PostgreSQL's JSONB refuses it -- a NUL character as U+FFFD, which
    PostgreSQL's text cannot hold at all (SQLite can, so no SQLite test saw it),
    and a surrogate UTF-8 cannot encode (v87): two halves of one character
    as that character, a half alone as U+FFFD. What the model sends is made
    storable before anything reads it (runtime.py), so a call and its replay
    see the same arguments."""
    if isinstance(x, str):
        if "\x00" in x:
            x = x.replace("\x00", "\ufffd")
        if not x.isascii():
            try:
                x.encode()                  # (fails on a surrogate alone)
            except UnicodeEncodeError:
                x = x.encode("utf-16-le", "surrogatepass").decode("utf-16-le", "replace")
        return x
    if isinstance(x, float) and not math.isfinite(x):
        return repr(x)
    if isinstance(x, dict):
        return {storable(k): storable(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [storable(v) for v in x]
    return x


def _json(obj: Any) -> str:
    return json.dumps(storable(obj))


def is_sqlite(engine: Engine) -> bool:
    return engine.dialect.name == "sqlite"


def id_sequence(tenant_id: str) -> str:
    """The PostgreSQL sequence a tenant's new ids come from. Named by a digest
    of the tenant's id: a sequence's name is an identifier (63 bytes, no
    hyphen unquoted), and a tenant's id may be 63 characters with hyphens.
    Migration 0002 names them the same way; never change one without the other."""
    return "ids_" + hashlib.sha256(tenant_id.encode()).hexdigest()[:24]


DB_TIMEOUT = 10.0       # seconds the service waits on the database (PASAR_DB_TIMEOUT, v83)


SQLITE_BUSY_SECONDS = 30.0      # a write waits for SQLite's one write lock this long


def make_engine(url: str, *, pool_size: int = 10, max_overflow: int = 20,
                echo: bool = False, timeout: float = DB_TIMEOUT) -> Engine:
    """An engine for SQLite or PostgreSQL.

    SQLite: one file, WAL so readers do not block the writer, foreign keys on,
    a 30-second busy wait, and transactions that say whether they write: a
    write begins IMMEDIATE, taking the write lock before it reads, so two
    writers cannot both read a balance and both add to it."""
    if url.startswith("sqlite"):
        engine = create_engine(url, echo=echo, pool_size=pool_size, max_overflow=max_overflow,
                               hide_parameters=True, json_serializer=_json,
                               connect_args={"check_same_thread": False,
                                             "timeout": SQLITE_BUSY_SECONDS})

        @event.listens_for(engine, "connect")
        def _connect(dbapi_conn, _record):            # noqa: ANN001
            dbapi_conn.isolation_level = None         # BEGIN is ours (below)
            cur = dbapi_conn.cursor()
            cur.execute("PRAGMA foreign_keys=ON")
            cur.execute("PRAGMA journal_mode=WAL")
            cur.execute(f"PRAGMA busy_timeout={int(SQLITE_BUSY_SECONDS * 1000)}")
            cur.execute("PRAGMA synchronous=NORMAL")
            # What is deleted is overwritten in the file (v89: an erasure is
            # erased), whatever the build's default.
            cur.execute("PRAGMA secure_delete=ON")
            cur.close()

        @event.listens_for(engine, "begin")
        def _begin(conn):                             # noqa: ANN001
            mode = "IMMEDIATE" if conn.get_execution_options().get("pasar_write") else "DEFERRED"
            conn.exec_driver_sql(f"BEGIN {mode}")

        return engine
    # hide_parameters: a failed statement's error never carries the values it
    # was given (a customer's address, what she said). timezone=UTC: the
    # server's own zone never decides what day a timestamp falls on.
    #
    # PostgreSQL that does not answer (v83) -- stopped, partitioned, a pooler
    # hung -- is waited on for `timeout` seconds at most, never as long as
    # the network holds a connection: a statement the server runs is ended by
    # it after 80% of that (statement_timeout, the connection kept); a
    # connection lent from the pool comes back within it or its socket is
    # shut down (Watchdog); a new one is made within 5 s or not at all
    # (connect_timeout); a free one is waited for as long (pool_timeout); a
    # session left inside a transaction is ended by the server after three
    # times it (idle_in_transaction_session_timeout); and the kernel gives up
    # on a peer that has gone silent (keepalives, tcp_user_timeout).
    #
    # And once it has been seen not to answer, it is not waited on by every
    # request in turn: until a connection answers again, a checkout is
    # refused at once, but for one at a time that tries it (Silence).
    ms = int(timeout * 1000)
    engine = create_engine(
        url, echo=echo, pool_size=pool_size, max_overflow=max_overflow, pool_recycle=1800,
        pool_timeout=timeout, poolclass=SilencePool, hide_parameters=True,
        json_serializer=_json,
        connect_args={"options": f"-c timezone=UTC -c statement_timeout={int(ms * 0.8)} "
                                 f"-c idle_in_transaction_session_timeout={ms * 3}",
                      "connect_timeout": max(2, int(min(timeout, 5))),
                      "keepalives": 1, "keepalives_idle": 10, "keepalives_interval": 5,
                      "keepalives_count": 3, "tcp_user_timeout": ms})
    silence = Silence(trial_seconds=max(30.0, 3 * timeout))
    engine.pool.pasar_silence = silence         # type: ignore[attr-defined]
    engine.pasar_silence = silence              # type: ignore[attr-defined]

    @event.listens_for(engine, "do_connect")
    def _dial(dialect, _record, cargs, cparams):      # noqa: ANN001
        if not in_checkout():                   # (a checkout was admitted whole)
            silence.admit()
        try:
            return dialect.connect(*cargs, **cparams)
        except dialect.loaded_dbapi.OperationalError as e:
            if no_answer(e):
                silence.silent("a connection could not be made")
            raise

    _check_on_checkout(engine, Watchdog(timeout, silence), silence)
    return engine


PING_AFTER = 10.0       # seconds idle in the pool past which a connection is pinged


class _Unset:
    pass


_DEADLINE = threading.local()


@contextmanager
def deadline(seconds: float | None) -> Iterator[None]:
    """The longest a connection taken in this block, in this thread, may be
    lent: `seconds`, or None for work an operator asked for that takes as
    long as it takes -- seeding a world, replaying a tenant, forgetting
    expired keys: no watchdog, and on PostgreSQL no statement or idle
    timeout in its transactions (v83)."""
    before = getattr(_DEADLINE, "seconds", _Unset)
    _DEADLINE.seconds = seconds
    try:
        yield
    finally:
        if before is _Unset:
            del _DEADLINE.seconds
        else:
            _DEADLINE.seconds = before


def unbounded() -> bool:
    """Whether this thread is in a deadline(None) block."""
    return getattr(_DEADLINE, "seconds", _Unset) is None


class Watchdog:
    """Every connection lent from the pool comes back within its deadline,
    or its socket is shut down: a statement waiting on a database that does
    not answer -- stopped, partitioned, a pooler hung -- then raises at once
    (the server closed the connection, as psycopg says), the pool replaces
    the connection, and the request is answered 503 (v83). The server's own
    statement_timeout ends what it is running first, keeping the connection;
    this is for when the server cannot answer at all.

    Lending and taking back cost a transaction one dictionary operation each,
    no lock and no wakeup: the watchdog looks every `every` seconds (a
    quarter of a second at most), so a deadline is kept to within that. It
    shuts down only the socket it was lent with -- the same file, by its
    inode, noted when the connection was made -- never one that took its
    descriptor's number since."""

    def __init__(self, seconds: float, silence: "Silence | None" = None):
        self.seconds = seconds
        self.silence = silence
        self.aborted = 0
        self.every = min(0.25, seconds / 4)
        self._lent: dict[int, tuple[float, int, tuple[int, int], bool]] = {}
        self._lock = threading.Lock()
        self._thread: threading.Thread | None = None

    def lend(self, key: int, sock: tuple[int, tuple[int, int]], seconds: float) -> None:
        """Watch `key`'s socket (its descriptor and identity) for `seconds`,
        the timeout at most. One lent for the whole timeout that has to be
        shut down says the database has stopped answering (Silence); one lent
        for less -- a readiness probe's 2 s, a rate limit's -- says only that
        it is slower than that."""
        seconds = min(seconds, self.seconds)
        self._lent[key] = (time.monotonic() + seconds, sock[0], sock[1],
                           seconds >= self.seconds)
        if self._thread is None:
            with self._lock:
                if self._thread is None:
                    self._thread = threading.Thread(target=self._run, daemon=True,
                                                    name="pasar-db-watchdog")
                    self._thread.start()

    def back(self, key: int) -> bool:
        """Whether `key` was lent and is back in time."""
        return self._lent.pop(key, None) is not None

    def _run(self) -> None:
        while True:
            time.sleep(self.every)
            try:
                self._look()
            except Exception:  # noqa: BLE001 -- the watchdog itself must not stop
                log.exception("the database watchdog failed a round")

    def _look(self) -> None:
        now = time.monotonic()
        for key, (due, fd, ident, whole) in list(self._lent.items()):
            if due > now or self._lent.pop(key, None) is None:
                continue                        # not due, or back meanwhile
            if _shut(fd, ident):
                self.aborted += 1
                if whole and self.silence is not None:
                    self.silence.silent(f"a connection lent did not answer in "
                                        f"{self.seconds:g}s")


SILENT_RETRY = 1.0      # seconds between tries of a database that has stopped answering
TOLD_EVERY = 60.0       # a silence is logged once a minute at most
log = logging.getLogger("pasar.db")
_CHECKOUT = threading.local()


def in_checkout() -> bool:
    """Whether this thread is inside a pool checkout admitted by Silence."""
    return getattr(_CHECKOUT, "depth", 0) > 0


class DatabaseSilent(PoolTimeout):
    """A checkout refused at once: the database has stopped answering
    (Silence). A pool timeout's kind, so that it is answered as one: 503."""


class Silence:
    """Whether this process's database has stopped answering, as it last
    saw: from a connection lent for the whole timeout that the watchdog had
    to shut down, or one that could not be made, until a connection answers
    again: one lent comes back in time.

    While it is silent a checkout is refused at once (DatabaseSilent), not
    waited on: a request that came during an outage would otherwise wait
    out its own timeout, holding a thread and a connection, and so would
    every one after it, until the pool and the threads ran out -- each
    bounded, and together without bound. One checkout at a time, every
    SILENT_RETRY seconds, is let through to try it for real: a request, a
    heartbeat, a lease given back; its answer, or any other connection's,
    ends the silence (v83)."""

    def __init__(self, retry: float = SILENT_RETRY, trial_seconds: float = 30.0):
        self.retry = retry
        self.trial_seconds = trial_seconds      # a trial not heard from in this long is lost
        self.since: float | None = None         # monotonic; None while it answers
        self.refused = 0
        self.spells = 0
        self._refused_before = 0
        self._until = 0.0
        self._trial: tuple[int, float] | None = None    # (thread, since)
        self._lock = threading.Lock()
        self._told = -TOLD_EVERY                # when a silence was last logged
        self._telling = False                   # this one was: its end is logged too

    def admit(self) -> None:
        """Return to take a connection; raise DatabaseSilent to be refused."""
        if self.since is None:
            return
        me = threading.get_ident()
        with self._lock:
            since = self.since
            if since is None:
                return
            now = time.monotonic()
            trial = self._trial
            if trial is not None and trial[0] == me:
                return
            if trial is not None and now - trial[1] > self.trial_seconds:
                trial = self._trial = None
            # An operator's unbounded work is no trial: nothing would end it.
            if trial is None and now >= self._until and not unbounded():
                self._trial = (me, now)
                return
            self.refused += 1
        raise DatabaseSilent(f"the database has not answered for {now - since:.0f}s")

    def silent(self, why: str) -> None:
        """A connection did not answer, or could not be made."""
        with self._lock:
            now = time.monotonic()
            if self.since is not None:
                return                          # (the trials' own ends set the next)
            self._until = now + self.retry
            self.since = now
            self.spells += 1
            self._refused_before = self.refused
            self._telling = now - self._told >= TOLD_EVERY
            if not self._telling:
                return
            self._told = now
        log.warning(f"the database has stopped answering ({why}): until it does, a request "
                    f"is answered 503 at once, and one at a time tries it every "
                    f"{self.retry:g}s (said once a minute at most)")

    def trial_over(self) -> None:
        """This thread's checkout failed: if it was the trial, another may
        try SILENT_RETRY seconds on -- or sooner after one that failed at
        once, a connection refused (a database restarting), which costs
        nothing to try again: twice as long as it took, a tenth of
        SILENT_RETRY at least."""
        if self._trial is None:
            return
        with self._lock:
            trial = self._trial
            if trial is not None and trial[0] == threading.get_ident():
                now = time.monotonic()
                self._trial = None
                self._until = now + min(self.retry, max(self.retry / 10, 2 * (now - trial[1])))

    def answered(self) -> None:
        if self.since is None:
            return
        with self._lock:
            if self.since is None:
                return
            took = time.monotonic() - self.since
            self.since, self._trial = None, None
            n = self.refused - self._refused_before
            if not self._telling:
                return
        log.warning(f"the database answers again, after {took:.1f}s; {n} "
                    f"{'checkout' if n == 1 else 'checkouts'} refused at once meanwhile")


class SilencePool(QueuePool):
    """QueuePool, refusing a checkout at once while its database is silent:
    before it waits for a connection or makes one. A checkout is admitted
    once, whole -- its wait, a connection made, a dead one found and
    replaced within it -- and a trial's that fails, wherever it fails, ends
    the trial."""

    pasar_silence: Silence | None = None

    def connect(self):                          # noqa: ANN201
        silence = self.pasar_silence
        if silence is None:
            return super().connect()
        silence.admit()
        depth = getattr(_CHECKOUT, "depth", 0)
        _CHECKOUT.depth = depth + 1
        try:
            return super().connect()
        except BaseException:
            silence.trial_over()
            raise
        finally:
            _CHECKOUT.depth = depth

    def recreate(self):                         # noqa: ANN202 -- engine.dispose()
        new = super().recreate()
        new.pasar_silence = self.pasar_silence
        return new


def _shut(fd: int, ident: tuple[int, int]) -> bool:
    """Shut down the socket on `fd` if it is still the one `ident` names --
    checked on a duplicate of it, so that the descriptor checked is the one
    shut down even if libpq closes `fd` and its number is taken meanwhile."""
    try:
        dup = os.dup(fd)
    except OSError:
        return False
    try:
        st = os.fstat(dup)
        if (st.st_dev, st.st_ino) != ident:
            return False
        sock = socket.socket(fileno=dup)
        dup = -1                                # the socket closes it
        try:
            sock.shutdown(socket.SHUT_RDWR)
        finally:
            sock.close()
        return True
    except OSError:
        return False
    finally:
        if dup >= 0:
            os.close(dup)


def _check_on_checkout(engine: Engine, watchdog: Watchdog | None = None,
                       silence: "Silence | None" = None) -> None:
    """A pooled connection is checked before it is lent: one used within
    PING_AFTER seconds by looking at its socket -- a server that ended the
    session (a restart, an administrator, a crash) leaves it readable or
    closed, and an idle session receives nothing -- and one idle longer by a
    round trip, as pool_pre_ping would on every checkout. A connection found
    dead is replaced before anyone sees it. A turn checks out a connection
    for each of its transactions: a ping each was an eighth of their round
    trips (docs/SERVICE.md, v80). The watchdog has it from before the check
    -- a ping to a server that does not answer is a wait like any other --
    until it is back. One lent and back in time says the database answers
    (Silence) -- not one made: a server can take connections and answer no
    statement."""
    engine.pasar_watchdog = watchdog            # type: ignore[attr-defined]

    @event.listens_for(engine, "connect")
    def _connected(dbapi_conn, record):           # noqa: ANN001
        record.info["pasar_used"] = time.monotonic()
        pgconn = getattr(dbapi_conn, "pgconn", None)
        if watchdog is not None and pgconn is not None:
            try:                                # the socket, as the watchdog will know it
                fd = pgconn.socket
                st = os.fstat(fd)
                record.info["pasar_sock"] = (fd, (st.st_dev, st.st_ino))
            except Exception:  # noqa: BLE001 -- no socket to watch: the check finds it
                pass

    @event.listens_for(engine, "checkin")
    def _returned(dbapi_conn, record):            # noqa: ANN001
        record.info["pasar_used"] = time.monotonic()
        if watchdog is not None and watchdog.back(id(record)) and dbapi_conn is not None \
                and silence is not None:
            silence.answered()

    if watchdog is not None:
        @event.listens_for(engine, "invalidate")
        def _dropped(_dbapi_conn, record, _exc):  # noqa: ANN001
            watchdog.back(id(record))
            if silence is not None and not in_checkout():
                silence.trial_over()            # (within one, the checkout's end says)

    @event.listens_for(engine, "checkout")
    def _lent(dbapi_conn, record, _proxy):        # noqa: ANN001
        from sqlalchemy.exc import DisconnectionError
        if watchdog is not None:
            seconds = getattr(_DEADLINE, "seconds", watchdog.seconds)
            sock = record.info.get("pasar_sock")
            if seconds is not None and sock is not None:
                watchdog.lend(id(record), sock, seconds)
        try:
            if time.monotonic() - record.info.get("pasar_used", 0.0) <= PING_AFTER:
                quiet = _quiet(dbapi_conn)
                if quiet:
                    return
                if quiet is False:
                    raise DisconnectionError("the server ended the session")
            try:                                  # idle long, or no way to tell: ping it
                engine.dialect.do_ping(dbapi_conn)
            except Exception as e:  # noqa: BLE001 -- any failure: a new connection
                raise DisconnectionError(f"ping failed: {type(e).__name__}") from None
        except DisconnectionError:
            if watchdog is not None:
                watchdog.back(id(record))
            raise


def _quiet(dbapi_conn: Any) -> bool | None:
    """True: an idle session the server has said nothing on -- open on this
    side, its socket with nothing to read. False: one it ended (an ended
    session sends its reason and closes, which reads as readable). None: no
    way to tell without a round trip (a driver other than psycopg 3, or the
    check failing), and the caller pings."""
    import select as _select
    pgconn = getattr(dbapi_conn, "pgconn", None)
    if pgconn is None:
        return None
    try:
        if dbapi_conn.closed or getattr(dbapi_conn, "broken", False):
            return False
        fd = pgconn.socket
        if hasattr(_select, "poll"):            # no FD_SETSIZE limit, unlike select()
            p = _select.poll()
            p.register(fd, _select.POLLIN | _select.POLLERR | _select.POLLHUP)
            return not p.poll(0)
        return not _select.select([fd], [], [], 0)[0]
    except Exception:  # noqa: BLE001 -- the check itself failed: ask the server
        return None


@contextmanager
def transaction(engine: Engine, *, write: bool, snapshot: bool = False) -> Iterator[Connection]:
    """One transaction. `write`: it will write, and on SQLite takes the write
    lock at its start. `snapshot`: on PostgreSQL every statement reads the
    same snapshot (REPEATABLE READ) -- SQLite's transactions always do."""
    opts: dict[str, Any] = {"pasar_write": write}
    if snapshot and not is_sqlite(engine):
        opts["isolation_level"] = "REPEATABLE READ"
    with engine.connect().execution_options(**opts) as conn:
        with conn.begin():
            if unbounded() and not is_sqlite(engine):   # an operator's long work (deadline)
                conn.exec_driver_sql("SET LOCAL statement_timeout = 0")
                conn.exec_driver_sql("SET LOCAL idle_in_transaction_session_timeout = 0")
            yield conn


SQLITE_UNAVAILABLE = {"BUSY", "LOCKED", "IOERR", "CANTOPEN", "FULL", "NOMEM", "PROTOCOL"}
# SQLSTATE classes that say the database could not answer: a connection
# exception, resources it ran out of, an operator's intervention (a statement
# ended at statement_timeout, a shutdown), a system error.
UNAVAILABLE_SQLSTATE = {"08", "53", "57", "58"}


def unavailable(e: BaseException) -> bool:
    """Whether `e` says the database did not answer, or could not -- a
    connection lost, refused, timed out or shut down by the watchdog, a
    statement it ended at statement_timeout, no free connection in the pool
    in time, a checkout refused while it is silent, SQLite's lock waited out
    -- and not that a statement was wrong, nor a conflict tried again (a
    serialization failure or a deadlock, SQLSTATE class 40, which psycopg
    also calls operational), nor a limit a statement ran into (class 54):
    what the service answers 503 for (v83)."""
    from sqlalchemy.exc import DBAPIError, OperationalError
    if isinstance(e, PoolTimeout):              # DatabaseSilent among them
        return True
    if not isinstance(e, DBAPIError):
        return False
    if e.connection_invalidated:                # SQLAlchemy saw the connection go
        return True
    orig = getattr(e, "orig", None)
    if isinstance(orig, sqlite3.Error):
        if not isinstance(e, OperationalError):
            return False
        # SQLite says "operational" of a missing table and a syntax error
        # too: only a lock waited out, or the file not there to be had, is
        # the database not answering.
        name = getattr(orig, "sqlite_errorname", None)        # Python 3.11+
        if name:
            return name.split("_")[1] in SQLITE_UNAVAILABLE
        return any(m in str(orig) for m in ("database is locked", "database table is locked",
                                            "disk I/O error", "unable to open database file",
                                            "database or disk is full"))
    code = getattr(orig, "sqlstate", None) or ""
    if not code:                                # the client's own: lost, refused, timed out
        return isinstance(e, OperationalError)
    return code[:2] in UNAVAILABLE_SQLSTATE


def no_answer(e: BaseException) -> bool:
    """Whether a connection that could not be made got no answer from the
    server -- timed out, refused, unreachable, closed as it started -- not
    one: a FATAL the server sent (too many connections, a password refused,
    no such database) is the server answering, and does not make it silent."""
    return "FATAL" not in str(e)


def create_all(engine: Engine) -> None:
    """The tables, for tests and a first local run; deployments migrate
    (alembic upgrade head)."""
    S.metadata.create_all(engine)


# ---------------------------------------------------------------------------
# Worlds
# ---------------------------------------------------------------------------

def world_tables(world: str) -> dict[str, dict[str, dict[str, Any]]]:
    """A starting world, by name -- a pure function of the name, so replay can
    rebuild it: "demo" is the benchmark's seed; "task:<id>" a task's world
    (the seed with its patch, as Database.fresh builds it); "synthetic:<n>"
    the seed's customers and their orders n times over, renamed, for load."""
    if world == "demo":
        return Database.fresh().tables
    if world.startswith("task:"):
        from ..rescore import all_tasks
        task = all_tasks().get(world[5:])
        if task is None:
            raise ValueError(f"no task {world[5:]!r}")
        return Database.fresh(task.db_patch).tables
    if world.startswith("synthetic:"):
        return _synthetic(int(world.split(":", 1)[1]))
    raise ValueError(f"unknown world {world!r}: demo, task:<id> or synthetic:<n>")


def _synthetic(n: int) -> dict[str, dict[str, dict[str, Any]]]:
    """The seed's customers, orders and everything that hangs off them, n
    times, each copy's ids suffixed -C0001...; catalog shared."""
    base = seed()
    out = {t: dict(rows) if t in CATALOG else {} for t, rows in base.items()}
    keys = {"users": "user_id", "orders": "order_id", "order_items": "order_item_id",
            "shipments": "shipment_id", "payments": "payment_id"}
    for i in range(1, n + 1):
        sfx = f"-C{i:04d}"
        for table, key in keys.items():
            for row in base[table].values():
                r = copy.deepcopy(row)
                r[key] = r[key] + sfx
                for ref in ("user_id", "order_id"):
                    if ref in r and ref != key:
                        r[ref] = r[ref] + sfx
                out[table][r[key]] = r
    return out


def world_digest(tables: dict[str, dict[str, dict[str, Any]]]) -> str:
    blob = json.dumps({t: tables[t] for t in S.WORLD_ORDER if t in tables}, sort_keys=True,
                      default=str)
    return hashlib.sha256(blob.encode()).hexdigest()[:16]


def _row_values(table: str, row: dict[str, Any]) -> dict[str, Any]:
    t, _ = S.WORLD_TABLES[table]
    cols = set(t.c.keys())
    extra = set(row) - cols
    if extra:
        raise StoreError(f"{table} row has fields the schema does not: {sorted(extra)}")
    return dict(row)


def seed_tenant(engine: Engine, tenant_id: str, name: str, world: str,
                daily_budget_picousd: int | None = None) -> str:
    """A tenant and its starting world, in one transaction. Returns the
    world's digest."""
    tables = world_tables(world)
    digest = world_digest(tables)
    slices(engine).forget(tenant_id)
    # A world of thousands of customers is seconds of inserts in one
    # transaction: an operator's long work, with no deadline (v83).
    with deadline(None), transaction(engine, write=True) as conn:
        conn.execute(insert(S.tenants).values(tenant_id=tenant_id, name=name, world=world,
                                              world_digest=digest,
                                              daily_budget_picousd=daily_budget_picousd))
        conn.execute(insert(S.id_counters).values(tenant_id=tenant_id, value=0))
        if conn.dialect.name == "postgresql":
            # Its new ids: a sequence (see _run_once), made with the tenant and
            # gone with it if the seeding fails -- PostgreSQL's DDL is transactional.
            conn.execute(text(f"CREATE SEQUENCE {id_sequence(tenant_id)} MINVALUE 1 START 1"))
        for table in S.WORLD_ORDER:
            rows = [{"tenant_id": tenant_id, "pos": i, **_row_values(table, r)}
                    for i, r in enumerate(tables.get(table, {}).values())]
            if rows:
                conn.execute(insert(S.WORLD_TABLES[table][0]), rows)
    if engine.dialect.name == "postgresql":
        # The planner's statistics count the tenant before its first turn, as
        # after any bulk load: until autovacuum's next ANALYZE they hold none
        # of it, and a tenant they do not count is planned as one row -- a
        # table's primary key prefix scanned for each of her orders, where its
        # (tenant, order) index is a lookup (WHAT_FAILED #74).
        filled = ", ".join(S.WORLD_TABLES[t][0].name for t in S.WORLD_ORDER if tables.get(t))
        with deadline(None), engine.connect().execution_options(
                isolation_level="AUTOCOMMIT") as conn:
            conn.exec_driver_sql(f"ANALYZE {filled}")
    return digest


# A new row's place: after every seeded row, in the order its customer's writes
# committed, and within one write in the order the tool made them -- the order
# the benchmark's dict would hold them in.
NEW_ROWS = 10 ** 12


def new_pos(customer_seq: int, i: int) -> int:
    return NEW_ROWS + customer_seq * 4096 + i


# ---------------------------------------------------------------------------
# A customer's slice, as the tools see it
# ---------------------------------------------------------------------------
#
# The statements a tool call runs are built once, with named parameters.
# Built for each call, a statement cost more CPU in SQLAlchemy than its round
# trip did -- every value coerced into a parameter, the statement's cache key
# computed anew -- and a tool call runs a dozen (docs/SERVICE.md, v80).

def _columns(t: Any) -> tuple[tuple[int, str], ...]:
    """(position, name) of the columns a tool sees, in the table's order. The
    names as plain str: SQLAlchemy's are a subclass, which copy.deepcopy
    rebuilds one by one."""
    return tuple((i, str(c.key)) for i, c in enumerate(t.c) if c.key not in S.SERVICE_COLUMNS)


_COLS = {table: _columns(t) for table, (t, _key) in S.WORLD_TABLES.items()}
_AT = {table: {str(c.key): i for i, c in enumerate(t.c)}
       for table, (t, _key) in S.WORLD_TABLES.items()}


def _plain(table: str, row: Any) -> dict[str, Any]:
    """A world row as the tools see it, from a `select(table)` row."""
    return {k: row[i] for i, k in _COLS[table]}


def _by(t: Any, column: str, many: bool, ordered: bool = True) -> Any:
    q = select(t).where(t.c.tenant_id == bindparam("tenant"),
                        t.c[column].in_(bindparam("ids", expanding=True)) if many
                        else t.c[column] == bindparam("id"))
    return q.order_by(t.c.pos) if ordered else q


_Q_USER = {table: _by(S.WORLD_TABLES[table][0], "user_id", False, table != "users")
           for table in ("users", "orders", "store_credit_grants", "vouchers")}
_Q_ORDERS = {table: _by(S.WORLD_TABLES[table][0], "order_id", True)
             for table in ("order_items", "shipments", "payments", "refunds", "returns",
                           "escalations", "seller_messages")}
_Q_KEYS = {table: _by(S.WORLD_TABLES[table][0], S.WORLD_TABLES[table][1], True, False)
           for table in ("products", "sellers")}
_Q_CLAIMS = _by(S.livestream_claims, "livestream_id", False)
_c = S.customers
_Q_SEQ = select(_c.c.write_seq).where(_c.c.tenant_id == bindparam("tenant"),
                                      _c.c.user_id == bindparam("user"))
# FOR NO KEY UPDATE: every writer of hers waits for it, and a foreign key's
# check on her row (opening a conversation of hers) does not -- with FOR
# UPDATE the two deadlocked (the review of v86).
_Q_SEQ_LOCKED = _Q_SEQ.with_for_update(key_share=True)
_Q_BUMP = (update(_c).where(_c.c.tenant_id == bindparam("tenant"),
                            _c.c.user_id == bindparam("user"))
           .values(write_seq=_c.c.write_seq + 1).returning(_c.c.write_seq))
_k = S.id_counters
_Q_COUNTER = (update(_k).where(_k.c.tenant_id == bindparam("tenant"))
              .values(value=_k.c.value + 1).returning(_k.c.value))
_Q_NEXTVAL = text("SELECT nextval(CAST(:seq AS regclass))")
_Q_OUTBOX = insert(S.outbox)
_a = S.actions
_Q_ACTIONS = select(_a.c.tool, _a.c.args, _a.c.ok, _a.c.error, _a.c.denied).where(
    _a.c.conversation_id == bindparam("cid")).order_by(_a.c.seq)
_Q_ACTIONS_BEFORE = select(_a.c.tool, _a.c.args, _a.c.ok, _a.c.error, _a.c.denied).where(
    _a.c.conversation_id == bindparam("cid"),
    _a.c.call_seq < bindparam("before")).order_by(_a.c.seq)

# The customer's own tables, as load_slice reads them: hers by user_id, and
# those of her orders by order_id.
_BY_USER = ("users", "orders", "store_credit_grants", "vouchers")
_BY_ORDER = tuple(_Q_ORDERS)
_SLICE = ("users", "orders", *_BY_ORDER, "store_credit_grants", "vouchers")
# Columns JSON cannot tell from an integer (it writes 5.0 as 5): read as floats.
_FLOATS = {table: tuple(str(c.key) for c in t.c if c.type.python_type is float)
           for table, (t, _key) in S.WORLD_TABLES.items()}


def _slice_statement() -> Any:
    """PostgreSQL: a customer's slice in one statement (v85) -- each of her
    tables one JSON array of its rows, in their order (`pos`), and her
    write_seq -- where load_slice() reads them one table a statement. One
    statement is one snapshot: the rows and the write_seq are one state of
    her world, with no transaction around them.

    Her orders are found once (`own`), and each of their tables read for one
    order at a time (LATERAL, OFFSET 0 so that it stays so): a lookup on its
    (tenant_id, order_id) index an order, however many rows her tenant has.
    That needs the planner's statistics to count her tenant -- seed_tenant()
    ends with ANALYZE -- for a tenant they do not count is one row to them:
    then `IN (SELECT ...)` was planned as each of the tenant's order items
    against each of its orders (214,000 buffers and 125 ms a slice), `= ANY`
    of her ids or a join from her orders as a scan of the tenant's rows with
    the ids a filter, and this as a primary key's prefix scanned for each of
    her orders (WHAT_FAILED #74)."""
    tenant, user = bindparam("tenant"), bindparam("id")
    o = S.orders.alias("o")
    own = select(o.c.order_id).where(o.c.tenant_id == tenant, o.c.user_id == user).cte("own")
    out = []
    for table in _SLICE:
        a = S.WORLD_TABLES[table][0].alias("r")
        if table in _BY_USER:
            rows = a.table_valued()
            agg = func.json_agg(rows if table == "users" else aggregate_order_by(rows, a.c.pos))
            q = select(agg).where(a.c.tenant_id == tenant, a.c.user_id == user)
        else:
            one = (select(a.table_valued().label("row"), a.c.pos)
                   .where(a.c.tenant_id == tenant, a.c.order_id == own.c.order_id)
                   .offset(literal_column("0")).lateral("x"))
            q = select(func.json_agg(aggregate_order_by(one.c.row, one.c.pos))).select_from(
                own.join(one, true()))
        out.append(q.scalar_subquery().label(table))
    seq = select(_c.c.write_seq).where(_c.c.tenant_id == tenant, _c.c.user_id == user)
    return select(seq.scalar_subquery().label("write_seq"), *out)


_Q_SLICE = _slice_statement()

# Tests set this: every slice read in one statement is checked against the
# same slice read one table at a time, and every slice or conversation kept
# from before against the database as it is (KeptDiffers if not).
CHECK_KEPT = os.environ.get("PASAR_CHECK_KEPT", "") == "1"
KEPT_CHECKS = [0]
KEPT_DIFFERED: list[str] = []       # every difference found, whatever became of the turn


class KeptDiffers(AssertionError):
    """What was kept, or read in one statement, is not what the database holds."""


def kept_differs(what: str) -> KeptDiffers:
    """A difference CHECK_KEPT found: noted (the suite asserts there are
    none), and raised to fail the turn that found it."""
    KEPT_DIFFERED.append(what)
    return KeptDiffers(what)


class Catalog:
    """Catalog rows this process has read -- products, sellers, a livestream's
    claims. No tool writes them (diff() refuses), so a row once read stays
    true, and a tool call reads them here instead of from the database: three
    fewer queries a call. One per engine (two databases may hold one tenant
    id), least recently used out past `size` entries."""

    def __init__(self, size: int = 50_000):
        self.size = size
        self._rows: OrderedDict[tuple, Any] = OrderedDict()
        self._lock = threading.Lock()

    def get(self, key: tuple) -> Any:
        with self._lock:
            v = self._rows.get(key)
            if v is not None:
                self._rows.move_to_end(key)
            return v

    def put(self, key: tuple, value: Any) -> None:
        with self._lock:
            self._rows[key] = value
            self._rows.move_to_end(key)
            while len(self._rows) > self.size:
                self._rows.popitem(last=False)


_CATALOGS: "weakref.WeakKeyDictionary[Engine, Catalog]" = weakref.WeakKeyDictionary()
_CATALOGS_LOCK = threading.Lock()


def catalog(engine: Engine) -> Catalog:
    with _CATALOGS_LOCK:
        c = _CATALOGS.get(engine)
        if c is None:
            c = _CATALOGS[engine] = Catalog()
        return c


class Slices:
    """Customers' slices as a tool call last read them, each with the write
    it was read at: the customer's write_seq, which every change to her
    world advances in the transaction or the statement that makes it
    (_run_once; batched.WRITE, which keeps the slice it leaves). A call that
    finds her write_seq where a slice was read uses that slice instead of
    reading a dozen tables again -- the same rows, and the same versions, by
    construction. One per engine (two databases may hold one tenant id),
    least recently used out past `size` customers; 0 keeps none.

    What it relies on: that nothing else changes a customer's world rows.
    Nothing in the service does -- replay reports a row changed behind its
    back as a difference -- and a deployment where another system writes them
    runs with PASAR_SLICE_CACHE=0. A slice is never changed in place: a call
    gets a copy to run its tool on (copy_world)."""

    def __init__(self, size: int = 2000):
        self.size = size
        self._rows: OrderedDict[tuple[str, str], tuple[int, Any, Any]] = OrderedDict()
        self._lock = threading.Lock()
        self.hits = self.misses = 0
        # Customers whose writes are contended, and until when (v86): a write
        # that lost to another of hers on a world it had just read -- her
        # writes go to the transaction, and wait for her lock, till then.
        self._contended: dict[tuple[str, str], float] = {}

    def contend(self, tenant_id: str, user_id: str, seconds: float) -> None:
        with self._lock:
            now = time.monotonic()
            if len(self._contended) > 4 * max(self.size, 256):
                self._contended = {k: t for k, t in self._contended.items() if t > now}
            self._contended[(tenant_id, user_id)] = now + seconds

    def contended(self, tenant_id: str, user_id: str) -> bool:
        with self._lock:
            until = self._contended.get((tenant_id, user_id))
            if until is None:
                return False
            if until <= time.monotonic():
                del self._contended[(tenant_id, user_id)]
                return False
            return True

    def get(self, tenant_id: str, user_id: str, seq: int) -> tuple[Any, Any] | None:
        with self._lock:
            got = self._rows.get((tenant_id, user_id))
            if got is None or got[0] != seq:
                self.misses += 1
                return None
            self._rows.move_to_end((tenant_id, user_id))
            self.hits += 1
            return got[1], got[2]

    def latest(self, tenant_id: str, user_id: str) -> tuple[int, Any, Any] | None:
        """The customer's slice kept last, and the write_seq it was read at --
        whatever her write_seq is now: a call that only reads runs on it and
        is recorded only if her write_seq is still that (v85)."""
        with self._lock:
            got = self._rows.get((tenant_id, user_id))
            if got is None:
                self.misses += 1
                return None
            self._rows.move_to_end((tenant_id, user_id))
            self.hits += 1
            return got

    def put(self, tenant_id: str, user_id: str, seq: int, tables: Any, versions: Any) -> None:
        if self.size <= 0:
            return
        with self._lock:
            got = self._rows.get((tenant_id, user_id))
            if got is not None and got[0] > seq:
                return                  # a later write's slice is already here
            self._rows[(tenant_id, user_id)] = (seq, tables, versions)
            self._rows.move_to_end((tenant_id, user_id))
            while len(self._rows) > self.size:
                self._rows.popitem(last=False)

    def forget(self, tenant_id: str, user_id: str | None = None) -> None:
        """A customer's slice, or every slice of a tenant (seeded anew: tests)."""
        with self._lock:
            for k in [k for k in self._rows if k[0] == tenant_id
                      and (user_id is None or k[1] == user_id)]:
                del self._rows[k]


_SLICES: "weakref.WeakKeyDictionary[Engine, Slices]" = weakref.WeakKeyDictionary()


def slices(engine: Engine) -> Slices:
    with _CATALOGS_LOCK:
        c = _SLICES.get(engine)
        if c is None:
            c = _SLICES[engine] = Slices()
        return c


_PLAIN = frozenset({str, int, float, bool, type(None)})


World = dict[str, dict[str, dict[str, Any]]]


def copy_world(tables: World) -> World:
    """A deep copy of world tables. Their rows hold plain values -- str, int,
    float, bool, None, as the columns do -- and a row of them is copied as a
    dict; any other row through copy.deepcopy. The same copy, in a twentieth
    of deepcopy's time."""
    return {name: {rid: (row.copy() if all(type(v) in _PLAIN for v in row.values())
                         else copy.deepcopy(row)) for rid, row in rows.items()}
            for name, rows in tables.items()}


def _catalog_rows(conn: Connection, cache: Catalog | None, tenant_id: str, table: str,
                  ids: list[str]) -> list[dict[str, Any]]:
    """Catalog rows by id, in their table's order: from the cache, the rest
    from the database."""
    key = S.WORLD_TABLES[table][1]
    got: list[tuple[int, dict[str, Any]]] = []
    missing = []
    for i in ids:
        hit = cache.get((tenant_id, table, i)) if cache else None
        (got.append(hit) if hit is not None else missing.append(i))
    if missing:
        pos = _AT[table]["pos"]
        for r in conn.execute(_Q_KEYS[table], {"tenant": tenant_id, "ids": missing}):
            entry = (int(r[pos]), _plain(table, r))
            if cache:
                cache.put((tenant_id, table, entry[1][key]), entry)
            got.append(entry)
    return [dict(row) for _pos, row in sorted(got, key=lambda e: e[0])]


def _claims(conn: Connection, cache: Catalog | None, tenant_id: str,
            livestream_id: str) -> list[dict[str, Any]]:
    hit = cache.get((tenant_id, "claims_of", livestream_id)) if cache else None
    if hit is None:
        hit = [_plain("livestream_claims", r) for r in conn.execute(
            _Q_CLAIMS, {"tenant": tenant_id, "id": livestream_id})]
        if cache:
            cache.put((tenant_id, "claims_of", livestream_id), hit)
    return [dict(r) for r in hit]


class StoreDatabase(Database):
    """The benchmark's Database over one customer's slice. Catalog rows the
    slice lacks are read on demand; new ids come from `allocate` -- the
    tenant's counter, or in a replay the ids the call was given."""

    def __init__(self, conn: Connection, tenant_id: str, tables,
                 allocate: Callable[[str], str], cache: Catalog | None = None):
        super().__init__(tables=tables)
        self._conn = conn
        self._tenant = tenant_id
        self._allocate = allocate
        self._cache = cache
        self.allocated: list[str] = []

    def next_id(self, prefix: str) -> str:
        new = self._allocate(prefix)
        self.allocated.append(new)
        return new

    def row(self, table: str, row_id: str):
        r = self.tables[table].get(row_id)
        if r is None and table in ("products", "sellers") and isinstance(row_id, str):
            got = _catalog_rows(self._conn, self._cache, self._tenant, table, [row_id])
            if got:
                r = self.tables[table][row_id] = got[0]
        return r

    def where(self, table: str, **kw: Any):
        if (table == "livestream_claims" and isinstance(kw.get("livestream_id"), str)
                and not any(c["livestream_id"] == kw["livestream_id"]
                            for c in self.tables[table].values())):
            for d in _claims(self._conn, self._cache, self._tenant, kw["livestream_id"]):
                self.tables[table][d["claim_id"]] = d
        return super().where(table, **kw)


def load_slice(conn: Any, tenant_id: str, user_id: str,
               cache: Catalog | None = None) -> tuple[
        dict[str, dict[str, dict[str, Any]]], dict[tuple[str, str], int]]:
    """The customer's rows, every table the tools read, and the version of
    each versioned row as read; the catalog rows they name, through `cache`.
    On PostgreSQL in one statement (v85: load_slice_at), elsewhere one table
    a statement."""
    if conn.dialect.name == "postgresql":
        got = load_slice_at(conn, tenant_id, user_id, cache)
        if got is None:
            raise StoreError(f"no customer {user_id!r} in tenant {tenant_id!r}")
        return got[1], got[2]
    return _load_slice_each(conn, tenant_id, user_id, cache)


def _load_slice_each(conn: Any, tenant_id: str, user_id: str,
                     cache: Catalog | None = None) -> tuple[
        dict[str, dict[str, dict[str, Any]]], dict[tuple[str, str], int]]:
    """load_slice(), one table a statement: SQLite's, and the reference the
    one statement is checked against (CHECK_KEPT)."""
    tables: dict[str, dict[str, dict[str, Any]]] = {t: {} for t in S.WORLD_TABLES}
    tables["notes"] = {}
    versions: dict[tuple[str, str], int] = {}

    def put(table: str, rows) -> list[dict[str, Any]]:
        key = S.WORLD_TABLES[table][1]
        cols, at, into = _COLS[table], _AT[table][key], tables[table]
        version = _AT[table]["version"] if table in VERSIONED else None
        out = []
        for r in rows:
            if version is not None:
                versions[(table, r[at])] = r[version]
            d = {k: r[i] for i, k in cols}
            into[d[key]] = d
            out.append(d)
        return out

    who = {"tenant": tenant_id, "id": user_id}
    put("users", conn.execute(_Q_USER["users"], who))
    orders = put("orders", conn.execute(_Q_USER["orders"], who))
    order_ids = [r["order_id"] for r in orders]
    if order_ids:
        theirs = {"tenant": tenant_id, "ids": order_ids}
        for table, q in _Q_ORDERS.items():
            put(table, conn.execute(q, theirs))
    for table in ("store_credit_grants", "vouchers"):
        put(table, conn.execute(_Q_USER[table], who))
    _with_catalog(conn, cache, tenant_id, tables)
    return tables, versions


def load_slice_at(conn: Any, tenant_id: str, user_id: str, cache: Catalog | None = None
                  ) -> tuple[int, dict[str, dict[str, dict[str, Any]]],
                             dict[tuple[str, str], int]] | None:
    """PostgreSQL: the customer's write_seq and her slice as of it, in one
    statement -- one snapshot, with or without a transaction around it --
    and the catalog rows it names; None if there is no such customer."""
    r = conn.execute(_Q_SLICE, {"tenant": tenant_id, "id": user_id}).one()
    if r.write_seq is None:
        return None
    tables: dict[str, dict[str, dict[str, Any]]] = {t: {} for t in S.WORLD_TABLES}
    tables["notes"] = {}
    versions: dict[tuple[str, str], int] = {}
    got = r._mapping
    for table in _SLICE:
        key = S.WORLD_TABLES[table][1]
        cols, floats, into = _COLS[table], _FLOATS[table], tables[table]
        versioned = table in VERSIONED
        for row in got[table] or ():
            d = {k: row[k] for _i, k in cols}
            for k in floats:
                if d[k] is not None:
                    d[k] = float(d[k])
            into[d[key]] = d
            if versioned:
                versions[(table, d[key])] = row["version"]
    _with_catalog(conn, cache, tenant_id, tables)
    return int(r.write_seq), tables, versions


# A customer's rows whole (v91), as erasure.py keeps them for replay: the
# columns the tools see, where each row stands (pos) and its version -- what
# the next writes to it read and write -- and her write_seq.
_WHOLE = {table: (*(k for _i, k in _COLS[table]), "pos",
                  *(("version",) if table in VERSIONED else ()),
                  *(("write_seq",) if table == "users" else ()))
          for table in _SLICE}


def her_rows(conn: Any, tenant_id: str, user_id: str
             ) -> tuple[int, dict[str, list[dict[str, Any]]]] | None:
    """Every row of the customer's -- hers, her orders and theirs, her credit
    grants and vouchers -- each table's in its order, as _WHOLE has them,
    and her write_seq: one state of her world. On PostgreSQL one statement
    (one snapshot, _Q_SLICE's), elsewhere one table a statement in the
    caller's transaction. None if there is no such customer."""
    out: dict[str, list[dict[str, Any]]] = {}
    if conn.dialect.name == "postgresql":
        r = conn.execute(_Q_SLICE, {"tenant": tenant_id, "id": user_id}).one()
        if r.write_seq is None:
            return None
        got = r._mapping
        for table in _SLICE:
            cols, floats = _WHOLE[table], _FLOATS[table]
            out[table] = rows = []
            for row in got[table] or ():
                d = {k: row[k] for k in cols}
                for k in floats:
                    if d[k] is not None:
                        d[k] = float(d[k])
                rows.append(d)
        return int(r.write_seq), out
    return _her_rows_each(conn, tenant_id, user_id)


def _her_rows_each(conn: Any, tenant_id: str, user_id: str
                   ) -> tuple[int, dict[str, list[dict[str, Any]]]] | None:
    """her_rows(), one table a statement: SQLite's, and the reference the
    one statement is checked against (the tests)."""
    out: dict[str, list[dict[str, Any]]] = {}
    seq = conn.execute(_Q_SEQ, {"tenant": tenant_id, "user": user_id}).scalar_one_or_none()
    if seq is None:
        return None

    def put(table: str, rows: Any) -> list[dict[str, Any]]:
        at = _AT[table]
        out[table] = [{k: r[at[k]] for k in _WHOLE[table]} for r in rows]
        return out[table]

    who = {"tenant": tenant_id, "id": user_id}
    put("users", conn.execute(_Q_USER["users"], who))
    ids = [r["order_id"] for r in put("orders", conn.execute(_Q_USER["orders"], who))]
    for table, q in _Q_ORDERS.items():
        put(table, conn.execute(q, {"tenant": tenant_id, "ids": ids}) if ids else ())
    for table in ("store_credit_grants", "vouchers"):
        put(table, conn.execute(_Q_USER[table], who))
    return int(seq), out


def put_her_rows(conn: Any, tenant_id: str, user_id: str,
                 rows: dict[str, list[dict[str, Any]]]) -> None:
    """Her world made `rows` (her_rows()'s): every row of hers deleted, theirs
    written -- replay's, on its scratch database, to start her where a
    snapshot left her (v91). Deleted children first, written parents first,
    for the foreign keys."""
    o = S.orders
    ids = [r.order_id for r in conn.execute(select(o.c.order_id).where(
        o.c.tenant_id == tenant_id, o.c.user_id == user_id))]
    for table in reversed(S.WORLD_ORDER):
        if table not in _WHOLE:
            continue
        t = S.WORLD_TABLES[table][0]
        if table in _BY_ORDER:
            if ids:
                conn.execute(delete(t).where(t.c.tenant_id == tenant_id, t.c.order_id.in_(ids)))
        else:
            conn.execute(delete(t).where(t.c.tenant_id == tenant_id, t.c.user_id == user_id))
    for table in S.WORLD_ORDER:
        if rows.get(table):
            conn.execute(insert(S.WORLD_TABLES[table][0]),
                         [{"tenant_id": tenant_id, **r} for r in rows[table]])


def _with_catalog(conn: Any, cache: Catalog | None, tenant_id: str,
                  tables: dict[str, dict[str, dict[str, Any]]]) -> None:
    """The catalog rows a slice names: the products of her order items, the
    sellers of her orders and of those products, the claims of the
    livestreams her orders came from."""
    product_ids = sorted({r["product_id"] for r in tables["order_items"].values()})
    for d in _catalog_rows(conn, cache, tenant_id, "products", product_ids):
        tables["products"][d["product_id"]] = d
    seller_ids = sorted({r["seller_id"] for r in tables["orders"].values()}
                        | {r["seller_id"] for r in tables["products"].values()})
    for d in _catalog_rows(conn, cache, tenant_id, "sellers", seller_ids):
        tables["sellers"][d["seller_id"]] = d
    for live in sorted({r["livestream_id"] for r in tables["orders"].values()
                        if r.get("livestream_id")}):
        for d in _claims(conn, cache, tenant_id, live):
            tables["livestream_claims"][d["claim_id"]] = d


def check_slice(on: Engine | Connection, tenant_id: str, user_id: str, seq: int,
                tables: Any, versions: Any, what: str) -> None:
    """CHECK_KEPT: `tables` against the customer's slice in the database,
    read one table a statement -- on `on`, a connection in the call's own
    transaction, or else in a snapshot of its own -- if her write_seq is
    still `seq` (a write since is no difference): key order and value types
    too (KeptDiffers)."""
    def read(c: Any) -> Any:
        now = c.execute(_Q_SEQ, {"tenant": tenant_id, "user": user_id}).scalar_one_or_none()
        if now is None or int(now) != seq:
            return None
        return _load_slice_each(c, tenant_id, user_id, None)

    if isinstance(on, Connection):
        got = read(on)
    else:
        with transaction(on, write=False, snapshot=True) as c:
            got = read(c)
    if got is None:
        return
    fresh, fresh_versions = got
    if repr(fresh) != repr(tables) or fresh_versions != versions:
        bad = [t for t in fresh if repr(fresh[t]) != repr(tables.get(t))]
        raise kept_differs(f"{what}: {tenant_id}/{user_id}'s slice at write {seq} is not the "
                           f"database's: {bad or 'versions'}")
    KEPT_CHECKS[0] += 1


class _Alone:
    """A connection in autocommit, made the first time a statement needs one:
    a call that only reads, on a slice kept, reads nothing unless the tool
    asks for a catalog row this process has never read (v85)."""

    def __init__(self, engine: Engine):
        self.engine, self.dialect, self._conn = engine, engine.dialect, None
        # What its statements raised. A tool takes any error of its own for
        # an answer (tools.call), so one the database raised under it -- a
        # catalog read, an id -- is noted here, and raised once the tool is
        # done, as a transaction the error had aborted would fail the call
        # (the review of v86: else its text was the tool's answer).
        self.failed: list[BaseException] = []

    def execute(self, *a: Any, **kw: Any) -> Any:
        try:
            if self._conn is None:
                self._conn = self.engine.connect().execution_options(
                    isolation_level="AUTOCOMMIT")
            return self._conn.execute(*a, **kw)
        except Exception as e:  # noqa: BLE001 -- noted, and raised
            self.failed.append(e)
            raise

    def close(self) -> None:
        if self._conn is not None:
            self._conn.close()
            self._conn = None


# ---------------------------------------------------------------------------
# Changes
# ---------------------------------------------------------------------------

def diff(before: dict[str, dict[str, dict[str, Any]]],
         after: dict[str, dict[str, dict[str, Any]]]) -> dict[str, Any]:
    """What a tool changed in the world tables: rows it inserted, and for each
    row it changed, each field's old and new value. A row it deleted is an
    error: no tool deletes."""
    inserts: dict[str, dict[str, Any]] = {}
    updates: dict[str, dict[str, dict[str, list[Any]]]] = {}
    for table in S.WORLD_TABLES:
        b, a = before.get(table, {}), after.get(table, {})
        gone = set(b) - set(a)
        if gone:
            raise StoreError(f"a tool deleted {table} rows {sorted(gone)}")
        for rid, row in a.items():
            if rid not in b:
                # A catalog row new since the call began was read on demand
                # (StoreDatabase.row): no tool creates catalog rows.
                if table not in CATALOG:
                    inserts.setdefault(table, {})[rid] = copy.deepcopy(row)
            elif row != b[rid]:
                if table in CATALOG:
                    raise StoreError(f"a tool changed catalog row {table} {rid}")
                fields = {k: [b[rid].get(k), v] for k, v in row.items() if b[rid].get(k) != v}
                updates.setdefault(table, {})[rid] = fields
    return {"insert": inserts, "update": updates}


def apply_changes(conn: Connection, tenant_id: str, changes: dict[str, Any],
                  versions: dict[tuple[str, str], int], customer_seq: int) -> None:
    """Write a tool's changes: each update only if the row is still the
    version read (Conflict if not), each insert in parent-first order, placed
    after everything before it (new_pos)."""
    for table, rows in changes["update"].items():
        t, key = S.WORLD_TABLES[table]
        for rid, fields in rows.items():
            values = {k: new for k, (_old, new) in fields.items()}
            stmt = update(t).where(t.c.tenant_id == tenant_id, t.c[key] == rid)
            if table in VERSIONED:
                stmt = stmt.where(t.c.version == versions[(table, rid)])
                values["version"] = versions[(table, rid)] + 1
            if conn.execute(stmt.values(**values)).rowcount != 1:
                raise Conflict(f"{table} {rid} changed under this write")
    for table in S.WORLD_ORDER:
        rows = changes["insert"].get(table)
        if rows:
            conn.execute(insert(S.WORLD_TABLES[table][0]),
                         [{"tenant_id": tenant_id, "pos": new_pos(customer_seq, i),
                           **_row_values(table, r)} for i, r in enumerate(rows.values())])


# ---------------------------------------------------------------------------
# A tool call
# ---------------------------------------------------------------------------

def result_digest(result: Any) -> str:
    """A tool result's fingerprint: what replay compares, key order aside."""
    blob = json.dumps(result, sort_keys=True, ensure_ascii=False, default=str)
    return hashlib.sha256(blob.encode()).hexdigest()[:16]


@dataclass
class ToolOutcome:
    result: dict[str, Any]              # what the model is shown
    is_write: bool
    actions: list[Action]               # what the call added to the action log
    world_seq: int                      # writes committed to the customer before it read
    changes: dict[str, Any] | None = None
    customer_seq: int | None = None     # the write it committed as, if it changed anything
    allocated: list[str] = field(default_factory=list)
    verified: list[str] = field(default_factory=list)
    attempts: int = 1
    seconds: float = 0.0

    @property
    def result_sha(self) -> str:
        return result_digest(self.result)


def _logged(name: str, args: Any) -> dict[str, Any]:
    """A call's arguments as the tools log a refused write: every parameter of
    the tool, None where not given."""
    if not isinstance(args, dict):
        return {}
    props = TOOLS[name]["schema"]["function"]["parameters"]["properties"] if name in TOOLS else args
    return {k: args.get(k) for k in props}


def _sgd(amount_minor: int, currency: str) -> Fraction:
    """An amount's value in SGD at the platform's rates (db.SGD_RATE), exactly:
    the money guard compares sums across currencies, and floats would let a
    sum that equals the order's total read as a hair over it, or under."""
    return (Fraction(int(amount_minor), 10 ** CURRENCY_EXPONENT[currency])
            * Fraction(str(SGD_RATE[currency])))


def _whole(amount: Any) -> bool:
    """An amount the tools' schema takes: a positive whole number. Anything
    else is the tool's to refuse, in its words."""
    return (not isinstance(amount, bool) and isinstance(amount, (int, float))
            and (not isinstance(amount, float) or amount.is_integer()) and amount > 0)


def money_guard(db: Database, name: str, args: Any) -> str | None:
    """The platform's own rules about money, beside the policy the model
    follows, checked once the tool's own answer would not come first (a
    customer the tools would refuse as unverified, an amount they would
    refuse as no integer):

    - store credit is given in the customer's account currency (P5.3): credit
      in another would be added to her balance as the wrong minor units;
    - what has gone back for an order -- its refunds, and store credit naming
      it, in any currency, valued in SGD at the platform's rates -- never
      passes what was paid for it.

    Credit that names no order is the policy's to bound, not the platform's:
    there is nothing paid to measure it against."""
    if name not in ("issue_refund", "issue_store_credit") or not isinstance(args, dict):
        return None
    amount = args.get("amount_minor")
    if not _whole(amount):
        return None
    currency = None
    if name == "issue_store_credit":
        uid = args.get("user_id")
        u = db.row("users", uid) if isinstance(uid, str) else None
        if u is None or uid not in db.verified or args.get("currency") not in CURRENCIES:
            return None
        currency = args["currency"]
        if currency != u["store_credit_currency"]:
            return (f"refused by the platform: store credit is given in the account's "
                    f"currency, {u['store_credit_currency']} (P5.3). Nothing was paid out.")
    order_id = args.get("order_id")
    if not isinstance(order_id, str) or not order_id:
        return None
    o = db.row("orders", order_id)
    if o is None or o["user_id"] not in db.verified:
        return None                 # the tool's own answer comes first
    currency = currency or o["currency"]          # a refund is in the order's (P5.2)
    back = (sum(_sgd(r["amount_minor"], r["currency"]) for r in db.where("refunds",
                                                                         order_id=order_id))
            + sum(_sgd(g["amount_minor"], g["currency"])
                  for g in db.where("store_credit_grants", order_id=order_id)))
    total = _sgd(o["total_minor"], o["currency"])
    if back + _sgd(int(amount), currency) > total:
        rate = _sgd(1, o["currency"])
        gone = fmt_money(int(back / rate), o["currency"])
        return (f"refused by the platform: {gone} of {fmt_money(o['total_minor'], o['currency'])} "
                f"has already gone back for order {order_id}, and this would take it past what "
                f"was paid. Nothing was paid out.")
    return None


def isolation_guard(changes: dict[str, Any], own_orders: set[str]) -> str | None:
    """A new row that names an order names one of this customer's. The tools
    cannot see another customer's orders (the slice holds none), but a store
    credit takes any order id it is given and writes it down; on the platform
    it may not."""
    for rows in changes["insert"].values():
        for row in rows.values():
            oid = row.get("order_id")
            if oid not in (None, "") and oid not in own_orders:
                return (f"refused by the platform: {oid} is not one of this customer's "
                        f"orders. Nothing was written.")
    return None


INT64 = 2 ** 63


def value_guard(changes: dict[str, Any]) -> str | None:
    """Amounts the store can hold: a new row's amount is a positive whole
    number of minor units, and no number leaves a 64-bit column's range. The
    tools grant a voucher of 0, or a credit of 10**19; a store refuses them."""
    for table, rows in changes["insert"].items():
        for row in rows.values():
            amount = row.get("amount_minor")
            if amount is not None and (not isinstance(amount, int) or isinstance(amount, bool)
                                       or not 0 < amount < INT64):
                return (f"refused by the platform: an amount is a positive whole number of "
                        f"minor units below {INT64:,}, not {amount!r}. Nothing was written.")
    for rows in (*changes["insert"].values(), *(
            {rid: {k: v[1] for k, v in f.items()} for rid, f in t.items()}
            for t in changes["update"].values())):
        for row in rows.values():
            for k, v in row.items():
                if isinstance(v, int) and not isinstance(v, bool) and not -INT64 <= v < INT64:
                    return (f"refused by the platform: {k} would be {v}, past what the store "
                            f"holds. Nothing was written.")
    return None


def _rule(e: Exception) -> str:
    """What a refused write broke, in the same words on either database --
    replay runs on SQLite whatever the call ran on -- and never the values it
    carried."""
    return "a value out of range" if isinstance(e, DataError) else "a rule of the store"


def _retryable(exc: BaseException) -> bool:
    """A conflict this call can be run again after: a row changed under it, or
    PostgreSQL gave up on the transaction (serialization failure, deadlock)."""
    if isinstance(exc, Conflict):
        return True
    return getattr(getattr(exc, "orig", None), "sqlstate", None) in ("40001", "40P01")


Record = Callable[[Connection, "ToolOutcome"], None]
# A call's record, standing alone (v85): True if written, False if the
# customer's write_seq is no longer the one the call ran on (nothing written).
# With its change to her world (v86: write_params, None for a call that
# changed nothing), one statement writes both, or neither.
RecordAlone = Callable[["ToolOutcome", "dict[str, Any] | None"], bool]
READ_TRIES = 3          # a read whose world keeps moving, run so many times before a transaction
WRITE_TRIES = 2         # a write: on the slice kept, then on her world read again (v86)
# A write that loses on a world it had just read: her writes are contended,
# and go to the transaction for so long (v86; the review's --hot runs).
CONTENDED_SECONDS = 1.0


def run_tool(engine: Engine, *, tenant_id: str, user_id: str, name: str, args: Any,
             verified: list[str], prior_actions: list[Action], strict_money: bool = True,
             record: Record | None = None, record_alone: RecordAlone | None = None,
             replay_ids: list[str] | None = None, lock: bool = True, attempts: int = 3,
             hooks: dict[str, Callable[[], None]] | None = None) -> ToolOutcome:
    """One tool call against the customer's slice, in its own transaction.

    `verified` and `prior_actions` are the conversation's: who it has verified
    and what it has called so far (initiate_return reads the latter).
    `record(conn, outcome)` writes the conversation's side -- the tool message,
    the audit rows -- in the same transaction as the world's change, so a call
    is either done and recorded or neither. A conflict runs the call again, up
    to `attempts` times, on what is there now.

    `record_alone(outcome, world)` (PostgreSQL): a call runs with no
    transaction -- on the slice kept for the customer, or one read in one
    statement -- and is recorded by it, a statement of its own that writes
    only while her write_seq is still the one the slice was read at: a call
    that only reads, or changed nothing, its record (v85); a call that
    changed her world, its change with its record (v86, batched.WRITE),
    her row locked as it begins. Else her world has moved on: the call runs
    again on it -- a read READ_TRIES times, a write on her world read anew
    once -- then in a transaction; so does a change the store refuses,
    recorded there as refused, one to a table WRITE does not write, and
    every write of a customer whose writes are contended (Slices.contend).
    The ids a try drew and did not keep are the next tries' to take.

    `replay_ids`: the ids the call was given when it ran (replay.py). `lock`
    and `hooks` are for tests: the customer's lock taken or not, and
    callbacks at two points of the transaction -- "after_read" (the slice read
    and the tool run, nothing written) and "before_commit" -- to hold one
    transaction open while another runs."""
    t0 = time.monotonic()
    tried = 0
    unused: list[str] = []          # ids drawn by a try that was not kept, in order
    if (record_alone is not None and lock and not hooks and replay_ids is None
            and engine.dialect.name == "postgresql"):
        outcome, tried = _run_alone(engine, tenant_id, user_id, name, args, verified,
                                    prior_actions, strict_money, record_alone, t0, unused)
        if outcome is not None:
            return outcome
    for attempt in range(tried + 1, tried + attempts + 1):
        try:
            return _run_once(engine, tenant_id, user_id, name, args, verified, prior_actions,
                             strict_money, record, replay_ids, lock, hooks or {}, attempt, t0,
                             unused)
        except Exception as e:  # noqa: BLE001 -- re-raised unless it is a conflict
            if attempt == tried + attempts or not _retryable(e):
                raise
            slices(engine).forget(tenant_id, user_id)       # run again on what is there now
            time.sleep(random.random() * 0.005 * (2 ** (attempt - tried)))
    raise AssertionError("unreachable")


def _tool_on(conn: Any, tenant_id: str, before: World, allocate: Callable[[str], str],
             cache: Catalog, name: str, args: Any, verified: list[str],
             prior_actions: list[Action], strict_money: bool
             ) -> tuple[dict[str, Any], StoreDatabase, dict[str, Any], int]:
    """The tool run on a copy of `before` (a kept slice is shared, and never
    changed): its result, the Database it ran on, what it changed -- nothing
    if the platform refused it -- and where its actions begin in the log."""
    db = StoreDatabase(conn, tenant_id, copy_world(before), allocate, cache)
    db.verified = set(verified)
    db.action_log = list(prior_actions)
    n_before = len(db.action_log)
    refusal = money_guard(db, name, args) if strict_money else None
    if refusal is not None:
        db.log(name, _logged(name, args), ok=False, error=refusal)
        result: dict[str, Any] = {"ok": False, "error": refusal}
    else:
        result = tool_call(db, name, args, checks=CHECKS)
    changes = diff(before, db.tables)
    if changes["insert"] or changes["update"]:
        refusal = isolation_guard(changes, set(before["orders"]))
        if refusal is not None:
            db.action_log[n_before:] = [Action(tool=name, args=_logged(name, args),
                                               ok=False, error=refusal)]
            result = {"ok": False, "error": refusal}
            changes = {"insert": {}, "update": {}}
    return result, db, changes, n_before


def _no_ids(prefix: str) -> str:
    raise StoreError(f"a read tool asked for a new {prefix} id")


# A new id for a call with no transaction (v86): the tenant's next, drawn
# only while the customer's write_seq is still the one the call runs on --
# else none, and the call runs again on her world as it is. A write that
# then loses to another of hers leaves what it drew to its next try
# (run_tool's `unused`); ids skip only where none comes: an id drawn by a
# try whose call then fails, or by a write that writes nothing.
_Q_NEXTVAL_IF = text("SELECT CASE WHEN write_seq = :seen THEN nextval(CAST(:seq AS regclass)) "
                     "END FROM customers WHERE tenant_id = :tenant AND user_id = :user")
# The guard of batched.WRITE: a row of hers not the version read.
_GUARDED = "22012"


def write_params(tenant_id: str, user_id: str, seq: int, changes: dict[str, Any],
                 versions: dict[tuple[str, str], int]) -> dict[str, Any] | None:
    """A call's change to the customer's world, as batched.WRITE's
    parameters (v86): what apply_changes() writes, the same rows with the
    same values -- each changed row's new fields and the version it was read
    at, each new row placed as new_pos() places it, her write_seq from `seq`
    to the next, an outbox ticket for each escalation. None if it changes a
    table WRITE does not, another customer's row, or a field WRITE does not
    write -- not a column, or the row's key, which apply_changes() would try
    and the database refuse: such a call runs in a transaction."""
    upd, ins = changes["update"], changes["insert"]
    if (set(upd) - {"users", *WRITE_UPDATES} or set(ins) - set(WRITE_INSERTS)
            or set(upd.get("users", {})) - {user_id}):
        return None
    for table, rows in upd.items():
        writable = {k for _i, k in _COLS[table]} - {S.WORLD_TABLES[table][1]}
        if any(set(fields) - writable for fields in rows.values()):
            return None

    def new(fields: dict[str, list[Any]]) -> dict[str, Any]:
        return {k: v for k, (_old, v) in fields.items()}

    mine = upd.get("users", {}).get(user_id)
    p: dict[str, Any] = {"w_tenant": tenant_id, "w_user": user_id, "w_seq": seq,
                         "w_user_f": None if mine is None else new(mine),
                         "w_user_v": None if mine is None else versions[("users", user_id)],
                         "o_rows": [{"user_id": user_id, **row}
                                    for row in ins.get("escalations", {}).values()]}
    for name in WRITE_UPDATES:
        rows = upd.get(name, {})
        p["u_" + name] = [{"k": rid, "v": versions[(name, rid)], "f": new(fields)}
                          for rid, fields in rows.items()]
        p["k_" + name] = list(rows)
        p["w_n_" + name] = len(rows)
    for name in WRITE_INSERTS:
        p["i_" + name] = [{"pos": new_pos(seq + 1, i), **_row_values(name, row)}
                          for i, row in enumerate(ins.get(name, {}).values())]
    return p


# What a slice's catalog rows are found by (_with_catalog): a write that
# changes one of these leaves a slice whose catalog is read again.
_NAMES_CATALOG = {"orders": {"seller_id", "livestream_id"}, "order_items": {"product_id"},
                  "products": {"seller_id"}}


def _left(before: World, versions: dict[tuple[str, str], int], changes: dict[str, Any],
          user_id: str) -> tuple[World, dict[tuple[str, str], int]] | None:
    """The customer's slice as a write leaves it (v86): `before` with what
    the write changed, as the database will read it back -- a changed row's
    fields where they were, a new row's in its table's order with what it
    did not set None, after every row before it -- and each changed row one
    version on, each new versioned row at 1. None where the write changed
    what its catalog rows are found by, or made a row a slice of hers would
    not read -- of a table it is not read from, or not hers: her world is
    read again. Rows it did not change are shared with `before`, as no slice
    is changed in place."""
    for table, rows in changes["update"].items():
        if any(set(fields) & _NAMES_CATALOG.get(table, set()) for fields in rows.values()):
            return None
    for table, rows in changes["insert"].items():
        if table in _BY_USER[2:]:
            if any(row.get("user_id") != user_id for row in rows.values()):
                return None
        elif table in _BY_ORDER and table != "order_items":
            if any(row.get("order_id") not in before["orders"] for row in rows.values()):
                return None
        else:
            return None
    tables, left = dict(before), dict(versions)
    for table, rows in changes["update"].items():
        into = tables[table] = dict(tables[table])
        for rid, fields in rows.items():
            row = dict(into[rid])
            row.update({k: v for k, (_old, v) in fields.items()})
            into[rid] = row
            if table in VERSIONED:
                left[(table, rid)] += 1
    for table, rows in changes["insert"].items():
        into = tables[table] = dict(tables[table])
        for rid, row in rows.items():
            into[rid] = {k: row.get(k) for _i, k in _COLS[table]}
            if table in VERSIONED:
                left[(table, rid)] = 1
    return tables, left


def _is_id(new: str, prefix: str) -> bool:
    """`new` is one of `prefix`'s ids: the prefix, then its number."""
    return new.startswith(prefix) and new[len(prefix):].isdigit()


def _run_alone(engine: Engine, tenant_id: str, user_id: str, name: str, args: Any,
               verified: list[str], prior_actions: list[Action], strict_money: bool,
               record_alone: RecordAlone, t0: float, unused: list[str]
               ) -> tuple[ToolOutcome | None, int]:
    """run_tool()'s call with no transaction: the outcome, recorded -- or
    None, and the tries that count, for the transaction to run it: after
    READ_TRIES tries of a read on a world that kept moving; after a write
    lost on her world read anew, which also marks her writes contended, and
    sends them to the transaction while they are; or at once for a change
    the store refuses (the transaction records it as refused, its savepoint
    the rare path now) or that WRITE does not write.

    A call that only reads, or that changed nothing, is recorded while her
    write_seq is still the slice's (v85). One that changed her world (v86)
    draws its ids while it is, and is written with its record by one
    statement that locks her row and writes only if it still is; the slice
    it leaves is kept for her next call. The ids a try drew and did not keep
    go back to `unused`, for the next try to take first."""
    kept, cache = slices(engine), catalog(engine)
    is_write = name in WRITE_TOOLS
    for attempt in range(1, (WRITE_TRIES if is_write else READ_TRIES) + 1):
        if is_write and kept.contended(tenant_id, user_id):
            return None, attempt - 1
        hit = kept.latest(tenant_id, user_id)
        conn = _Alone(engine)
        moved: list[bool] = []

        def allocate(prefix: str) -> str:
            if moved:                           # this try is over: draw nothing more
                return f"{prefix}~moved"
            if unused and _is_id(unused[0], prefix):
                return unused.pop(0)
            n = conn.execute(_Q_NEXTVAL_IF, {"seen": seq, "seq": id_sequence(tenant_id),
                                             "tenant": tenant_id, "user": user_id}).scalar()
            if n is None:
                moved.append(True)
                return f"{prefix}~moved"
            return f"{prefix}{int(n):04d}"

        try:
            if hit is None:
                got = load_slice_at(conn, tenant_id, user_id, cache)
                if got is None:
                    raise StoreError(f"no customer {user_id!r} in tenant {tenant_id!r}")
                seq, before, versions = got
                kept.put(tenant_id, user_id, seq, before, versions)
                what = "a slice read in one statement"
            else:
                seq, before, versions = hit
                what = "a slice kept"
            result, db, changes, n_before = _tool_on(conn, tenant_id, before,
                                                     allocate if is_write else _no_ids, cache,
                                                     name, args, verified, prior_actions,
                                                     strict_money)
        finally:
            conn.close()
        if conn.failed:
            raise conn.failed[0]

        def not_kept() -> None:
            # What this try drew, and what it took of `unused`, is the next's.
            unused[:0] = [i for i in db.allocated if "~" not in i]

        def lost() -> tuple[None, int] | None:
            """Her world moved under this try: read it again -- or, if it had
            just been read, her writes are contended: the transaction's."""
            kept.forget(tenant_id, user_id)
            not_kept()
            if is_write and hit is None:
                kept.contend(tenant_id, user_id, CONTENDED_SECONDS)
                return None, attempt
            return None

        if moved:
            if (gone := lost()) is not None:
                return gone
            continue
        writes = bool(changes["insert"] or changes["update"])
        if writes and not is_write:
            raise StoreError(f"read tool {name} changed the world")
        refusal = value_guard(changes) if writes else None
        if refusal is not None:
            db.action_log[n_before:] = [Action(tool=name, args=_logged(name, args),
                                               ok=False, error=refusal)]
            result, writes = {"ok": False, "error": refusal}, False
        if CHECK_KEPT:
            check_slice(engine, tenant_id, user_id, seq, before, versions, what)
        world = write_params(tenant_id, user_id, seq, changes, versions) if writes else None
        if writes and world is None:
            not_kept()
            return None, attempt - 1
        outcome = ToolOutcome(result=result, is_write=is_write,
                              actions=db.action_log[n_before:], world_seq=seq,
                              changes=changes if writes else None,
                              customer_seq=seq + 1 if writes else None,
                              allocated=list(db.allocated) if writes else [],
                              verified=sorted(db.verified), attempts=attempt,
                              seconds=time.monotonic() - t0)
        try:
            done = record_alone(outcome, world)
        except (IntegrityError, DataError, OperationalError) as e:
            if world is None:
                raise
            guarded = getattr(getattr(e, "orig", None), "sqlstate", None) == _GUARDED
            # A row of hers changed behind her write_seq (the guard), or the
            # statement lost a deadlock or a serialization: nothing of it was
            # written -- a statement is all or nothing -- and it is a lost try.
            if guarded or (isinstance(e, OperationalError) and _retryable(e)):
                if (gone := lost()) is not None:
                    return gone
                continue
            if isinstance(e, OperationalError):
                raise
            not_kept()
            return None, attempt - 1        # the store refused it: the transaction records so
        if done:
            if writes:
                try:
                    left = _left(before, versions, changes, user_id)
                except Exception:  # noqa: BLE001 -- the write stands; her slice is read again
                    left = None
                if left is None:
                    kept.forget(tenant_id, user_id)
                else:
                    kept.put(tenant_id, user_id, seq + 1, *left)
            return outcome, attempt
        if (gone := lost()) is not None:
            return gone
    return None, (WRITE_TRIES if is_write else READ_TRIES)


def _run_once(engine: Engine, tenant_id: str, user_id: str, name: str, args: Any,
              verified: list[str], prior_actions: list[Action], strict_money: bool,
              record: Record | None, replay_ids: list[str] | None, lock: bool,
              hooks: dict[str, Callable[[], None]], attempt: int, t0: float,
              unused: list[str] | None = None) -> ToolOutcome:
    is_write = name in WRITE_TOOLS
    # SQLite: a transaction that writes anything -- the world, or only the
    # audit rows -- takes the write lock at BEGIN. PostgreSQL: a read reads one
    # snapshot (REPEATABLE READ), so the slice it loads is one state of the
    # world; a write reads under the customer's lock, the latest state.
    with transaction(engine, write=is_write or record is not None,
                     snapshot=not is_write) as conn:
        who = {"tenant": tenant_id, "user": user_id}
        # The customer's lock: every write to her world waits here.
        world_seq = conn.execute(_Q_SEQ_LOCKED if is_write and lock and not is_sqlite(engine)
                                 else _Q_SEQ, who).scalar_one_or_none()
        if world_seq is None:
            raise StoreError(f"no customer {user_id!r} in tenant {tenant_id!r}")
        world_seq = int(world_seq)
        cache, kept = catalog(engine), slices(engine)
        # Her slice as of this write_seq: read before, or read now and kept.
        # `before` is never changed (a cached slice is shared); the tool runs
        # on a copy of it.
        hit = kept.get(tenant_id, user_id, world_seq)
        if hit is None:
            before, versions = load_slice(conn, tenant_id, user_id, cache)
            kept.put(tenant_id, user_id, world_seq, before, versions)
        else:
            before, versions = hit
        if CHECK_KEPT and (hit is not None or conn.dialect.name == "postgresql"):
            # On this transaction's connection: what it holds is what is checked.
            check_slice(conn, tenant_id, user_id, world_seq, before, versions,
                        "a slice kept" if hit is not None else "a slice read in one statement")
        given = None if replay_ids is None else list(replay_ids)
        spare = [0]

        def allocate(prefix: str) -> str:
            if given is not None:
                if not given:
                    # A call that kept no id (refused after it asked for one):
                    # what it is given is thrown away with its rows -- or, if
                    # this time it writes them, replay reports the difference.
                    spare[0] += 1
                    return f"{prefix}~{spare[0]}"
                if not given[0].startswith(prefix):
                    raise StoreError(f"replay: the call asked for a {prefix} id where its "
                                     f"log holds {given[0]}")
                return given.pop(0)
            if unused and _is_id(unused[0], prefix):
                # Drawn by this call's try with no transaction, and not kept
                # (v86): it names what this try makes, as it would have.
                return unused.pop(0)
            if is_sqlite(engine):
                # One writer at a time: the counter's row costs nothing to hold.
                n = conn.execute(_Q_COUNTER, {"tenant": tenant_id}).scalar_one()
            else:
                # The tenant's sequence: its next value at once, with no lock held
                # to commit. The counter's row was held from a write's first new id
                # to its commit, and every write of the tenant that made a row
                # waited behind it (docs/SERVICE.md, Measured). What a sequence
                # gives is never taken back: a call rolled back -- a conflict run
                # again -- leaves a gap, which replay does not mind (it gives each
                # call its recorded ids), and a fresh tenant's one conversation
                # still names what it makes as the benchmark's episode does.
                n = conn.execute(_Q_NEXTVAL, {"seq": id_sequence(tenant_id)}).scalar_one()
            return f"{prefix}{int(n):04d}"

        result, db, changes, n_before = _tool_on(conn, tenant_id, before, allocate, cache, name,
                                                 args, verified, prior_actions, strict_money)
        if "after_read" in hooks:
            hooks["after_read"]()
        seq = None
        if changes["insert"] or changes["update"]:
            if not is_write:
                raise StoreError(f"read tool {name} changed the world")
            refusal = value_guard(changes)
            if refusal is None:
                try:
                    # A savepoint: a change the database refuses (a rule no guard
                    # foresaw) is undone alone, and the call is still recorded,
                    # as refused, in this transaction.
                    with conn.begin_nested():
                        seq = int(conn.execute(_Q_BUMP, who).scalar_one())
                        apply_changes(conn, tenant_id, changes, versions, seq)
                        # The transactional outbox: the ticket a human picks up is
                        # written with the escalation, or not at all.
                        for row in changes["insert"].get("escalations", {}).values():
                            conn.execute(_Q_OUTBOX, {"tenant_id": tenant_id,
                                                     "user_id": user_id,
                                                     "topic": "escalation.created",
                                                     "payload": {"user_id": user_id, **row}})
                except (IntegrityError, DataError) as e:
                    seq = None
                    refusal = (f"refused by the platform: the store does not accept this "
                               f"change ({_rule(e)}). Nothing was written.")
            if refusal is not None:
                db.action_log[n_before:] = [Action(tool=name, args=_logged(name, args),
                                                   ok=False, error=refusal)]
                result = {"ok": False, "error": refusal}
                changes = {"insert": {}, "update": {}}
        outcome = ToolOutcome(result=result, is_write=is_write,
                              actions=db.action_log[n_before:], world_seq=int(world_seq),
                              changes=changes if seq is not None else None, customer_seq=seq,
                              allocated=list(db.allocated) if seq is not None else [],
                              verified=sorted(db.verified), attempts=attempt,
                              seconds=time.monotonic() - t0)
        if "before_commit" in hooks:
            hooks["before_commit"]()
        if record is not None:
            record(conn, outcome)
    if seq is not None:
        # Committed: the slice it ran on is her world before this write. The
        # next call reads her world again rather than try that first (v85).
        kept.forget(tenant_id, user_id)
    return outcome


# ---------------------------------------------------------------------------
# The whole tenant, for the benchmark's verifier
# ---------------------------------------------------------------------------

def tenant_world(conn: Connection, tenant_id: str) -> dict[str, dict[str, dict[str, Any]]]:
    """Every world row the tenant holds, keyed as the benchmark's tables are."""
    out: dict[str, dict[str, dict[str, Any]]] = {}
    for table, (t, key) in S.WORLD_TABLES.items():
        out[table] = {}
        for r in conn.execute(select(t).where(t.c.tenant_id == tenant_id)
                              .order_by(t.c.pos, t.c[key])):
            d = _plain(table, r)
            out[table][d[key]] = d
    out.setdefault("notes", {})
    return out


def conversation_actions(conn: Connection, conversation_id: str,
                         before_call: int | None = None) -> list[Action]:
    """The conversation's action log, as the benchmark's Database keeps it;
    with `before_call`, as it stood when that call ran."""
    rows = (conn.execute(_Q_ACTIONS, {"cid": conversation_id}) if before_call is None else
            conn.execute(_Q_ACTIONS_BEFORE, {"cid": conversation_id, "before": before_call}))
    return [Action(tool=r.tool, args=dict(r.args or {}), ok=bool(r.ok), error=r.error,
                   denied=bool(r.denied)) for r in rows]


_KEY = re.compile(r"[^A-Za-z0-9_.:-]")


def safe_id(text: str, limit: int = 64) -> str:
    return _KEY.sub("-", text)[:limit]
