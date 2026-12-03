# CLAUDE.md — pasarbench

Claude Code reads this file at the start of every session. It carries what the
earlier chat sessions knew (v1 → v85), so a new session can pick the work up
where it stopped. Keep it current: when a version ships, update "Where it
stands" and "Next".

## What this project is

pasarbench is a benchmark for customer-service agents on an online marketplace
(the benchmark itself: tasks, worlds, tools, reference solutions, verifier).
Around it is a **live agent service** that serves the same agent as a
commercial shopping-support API. The service was built to show that this is a
real project, covering seven areas: system determinism, performance and
concurrency, data and storage, interfaces and protocols, testing and QA, cost
accounting, and the core tech stack.

Stack: FastAPI/uvicorn, SQLAlchemy 2 Core, psycopg 3, PostgreSQL 16 (SQLite
also supported), anyio, httpx, pydantic, Prometheus, Alembic, Docker.

## Where things are

- `pasarbench/service/app.py` — HTTP API, idempotency keys, error mapping.
- `pasarbench/service/runtime.py` — a turn: lease, model steps, tool calls,
  finish; `Histories` (conversations kept between turns); `Runtime.alone()`
  (one autocommit statement).
- `pasarbench/service/store.py` — the customer's world ("slice"), `run_tool`,
  the slice cache (`Slices`), the one-statement slice read, `seed_tenant`.
- `pasarbench/service/batched.py` — PostgreSQL one-statement writes
  (STEP, FINISH, RECORD, READ, OPEN) as data-modifying CTEs.
- `pasarbench/service/config.py` — every `PASAR_*` setting.
- `tests/test_service.py` — the service suite.
- `scripts/load_test.py` — load test (`--statements`, `--db-latency-ms`,
  `--root`, `--concurrency`, `--turns`).
- `docs/SERVICE.md` — the service's design, its measurements by version, and
  the roadmap ("Not built yet, in the order they matter").
- `docs/WHAT_FAILED.md` — numbered entries (latest: #74) of what went wrong and
  how it was found and fixed.
- `README.md` — status table, one row per area, with each version's line.

## How to run things

```bash
bash run_tests.sh                       # everything, as CI runs it
python -m tests.test_service            # service suite: 160 checks on SQLite
PASAR_TEST_POSTGRES_URL=postgresql+psycopg://USER@HOST:PORT/DB \
  python -m tests.test_service          # + 87 on PostgreSQL (the DB is wiped)
python scripts/load_test.py --database-url postgresql+psycopg://... \
  --turns 400 --concurrency 1 --statements --json out.json
```

The suite turns on `store.CHECK_KEPT`: every slice and conversation used from a
cache is compared with the database, and any difference fails the suite.

## How a version is made (the routine every version followed)

1. Pick the roadmap's first item in `docs/SERVICE.md`.
2. Count/measure first (for PostgreSQL work, `--statements` with
   `pg_stat_statements` loaded and `track_utility=on`).
3. Build it. PostgreSQL gets the fast path; SQLite behaviour stays unchanged
   unless the version is about SQLite.
4. Test on both databases; add tests for every new behaviour and every fix.
5. Measure the new version against the previous one: alternating runs, 3 runs
   each at 1 and 16 clients, 2 each with `--db-latency-ms 1`. Report median and
   range, server CPU per turn, p50/p95/p99, and the statements a turn.
6. An independent review (a separate agent, its own PostgreSQL cluster/port)
   tries to break it; fix everything it reproduces, then measure again if code
   changed.
7. Document it: a `### <name> (vNN)` section in SERVICE.md's Measured part, the
   intro bullet, the test table, the roadmap; a WHAT_FAILED entry if anything
   failed; the README status row.
8. Run the full suite and lint (pyflakes must not get worse), then commit.

Commit messages: `vNN: <short title>` plus one body paragraph. Keep them free
of `#`, `!`, `$` and backticks (the user's shell is zsh).

## Conventions that matter

- **SQLAlchemy parameter names inside DML CTEs must not equal a column name**
  of a table the statement writes; SQLAlchemy would add them to SET/VALUES.
  Prefix them (`l_`, `m_`, `e_`, `t_`, `v_`, `d_`, `f_`, `w_`). A test checks this.
- Statements are built once at import, never per call.
- Every write to a conversation's messages or actions advances its counters
  (`batched.COUNTERS`) in the same statement; the history cache relies on it.
- A read's record is gated on the customer's `write_seq`; a write forgets the
  kept slice after it commits.
- Seeding a tenant ends with `ANALYZE` (WHAT_FAILED #74: plans on stale
  statistics).
- Docs are written in the project's plain, measured voice: numbers measured,
  never estimated; what it does not do is stated too.

## Safety rules (from the user; keep them)

- Never read, print, commit or copy `.env` or any API key. Keys come only from
  the environment; `docker-compose` must not load `.env` by default
  (`${VAR:-}` only); `.dockerignore` excludes `.env`, traces, logs, data.
- Never send one provider's key to another provider or a local server; keep
  keys out of logs, Modal jobs and `models_check.txt`.
- Don't test the user's keys, and don't launch GPU or Modal jobs; the user runs
  those.
- Ask before pushing, deleting, or anything that can't be undone.

## Where it stands (v85, delivered 2026-11-02)

- v84: one statement a step on PostgreSQL (30.8 statements a turn, from 60.7).
- v85: fewer reads a turn: slice in one statement, a read tool call as its
  record alone, conversation history kept between turns, lease taken only if a
  turn may run. 14.6 statements and 0.6 transactions a turn; with the database
  1.4 ms further off, a turn's p50 is 57 ms (v84: 88).
- Tests: 160 SQLite + 87 PostgreSQL checks, all passing.

## Next

v86 — **Fewer statements a write** (roadmap item 1): a tool call that writes is
about ten statements in a transaction (BEGIN, the customer's lock, an id, a
savepoint, write_seq, rows, outbox, record, COMMIT), about a third of a turn's
statements. Ideas: merge the lock and the write_seq check into one statement
gated on the slice's seq (as reads are); make the savepoint the rare retry path.
