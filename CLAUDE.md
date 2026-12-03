# CLAUDE.md — pasarbench

Claude Code reads this file at the start of every session. It carries what the
earlier chat sessions knew (v1 → v85) and what Claude Code sessions added
(v86 →), so a new session can pick the work up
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
- `pasarbench/service/store.py` — the customer's world ("slice"), `run_tool`
  (`_run_alone`: a call with no transaction; `_run_once`: the transaction),
  the slice cache (`Slices`, and its contended customers), the one-statement
  slice read, `write_params`/`_left` (v86), `seed_tenant`.
- `pasarbench/service/batched.py` — PostgreSQL one-statement writes
  (STEP, FINISH, RECORD, READ, WRITE, OPEN) as data-modifying CTEs.
- `pasarbench/service/config.py` — every `PASAR_*` setting.
- `tests/test_service.py` — the service suite.
- `scripts/load_test.py` — load test (`--statements`, `--db-latency-ms`,
  `--root`, `--concurrency`, `--turns`).
- `docs/SERVICE.md` — the service's design, its measurements by version, and
  the roadmap ("Not built yet, in the order they matter").
- `docs/WHAT_FAILED.md` — numbered entries (latest: #75) of what went wrong and
  how it was found and fixed.
- `README.md` — status table, one row per area, with each version's line.

## How to run things

```bash
bash run_tests.sh                       # everything, as CI runs it
python -m tests.test_service            # service suite: 160 checks on SQLite
PASAR_TEST_POSTGRES_URL=postgresql+psycopg://USER@HOST:PORT/DB \
  python -m tests.test_service          # + 107 on PostgreSQL (the DB is wiped)
python scripts/load_test.py --database-url postgresql+psycopg://... \
  --turns 400 --concurrency 1 --statements --json out.json
```

The suite turns on `store.CHECK_KEPT`: every slice and conversation used from a
cache is compared with the database, and any difference fails the suite. A test
function that raises is recorded as a failure and the rest still run.

**On the user's Mac** (macOS, Apple M5, since v86): the interpreter is the
repo's `.venv` (`uv venv`; `requirements-service.txt` + `pyflakes`), and
PostgreSQL 16 comes from Homebrew (`postgresql@16`; binaries in
`/opt/homebrew/opt/postgresql@16/bin`). Make a cluster with `initdb`; in its
`postgresql.conf` set `unix_socket_directories = ''` when the data directory's
path is long (macOS caps a socket path at 103 bytes) and connect over
127.0.0.1, and for counting set `shared_preload_libraries = 'pg_stat_statements'`,
`pg_stat_statements.track = top` (`all` also counts the foreign keys' own checks:
40 statements a turn instead of 15) and `pg_stat_statements.track_utility = on`;
`CREATE EXTENSION pg_stat_statements` in the database the load test uses. On
macOS the suite skips the profiler's checks (no per-thread CPU clocks) and
SQLite shows 156 passed and 3 skipped; the load test reads the server's CPU with
`ps` and the machine's with `host_statistics`. Numbers measured here are not
comparable with the earlier 2-vCPU Linux ones: measure the previous version
again beside the new one (`--root` on a `git archive` of its commit).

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
   changed. (v86 also put each new check's defect back into a copy of the code
   and saw the check fail: 20 mutants, 20 caught.)
7. Document it: a `### <name> (vNN)` section in SERVICE.md's Measured part, the
   intro bullet, the test table, the roadmap; a WHAT_FAILED entry if anything
   failed; the README status row.
8. Run the full suite and lint (pyflakes must not get worse), then commit.

Commit messages: `vNN: <short title>` plus one body paragraph. Keep them free
of `#`, `!`, `$` and backticks (the user's shell is zsh).

## Conventions that matter

- **SQLAlchemy parameter names inside DML CTEs must not equal a column name**
  of a table the statement writes; SQLAlchemy would add them to SET/VALUES.
  Prefix them (`l_`, `m_`, `e_`, `t_`, `v_`, `d_`, `f_`, `w_`, and for WRITE `u_`,
  `i_`, `o_`, `k_`). A test checks this. A JSONB parameter that may be None
  takes `JSONB(none_as_null=True)`, or None is JSON's `null`, not NULL (#75).
- Statements are built once at import, never per call.
- Every write to a conversation's messages or actions advances its counters
  (`batched.COUNTERS`) in the same statement; the history cache relies on it.
- A read's record is gated on the customer's `write_seq`; so is a write's
  statement (WRITE), which keeps the slice it leaves (`store._left`); the
  transaction path forgets the slice after it commits.
- The customer's row is locked `FOR NO KEY UPDATE` (never `FOR UPDATE`, which
  deadlocks with her foreign keys' checks: #75).
- A statement the planner might plan as a scan gets a test that EXPLAINs it on
  a tenant among others (#74, #75); for WRITE, as a custom and a generic plan.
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

## Where it stands (v86, delivered 2026-12-03)

- v84: one statement a step on PostgreSQL (30.8 statements a turn, from 60.7).
- v85: fewer reads a turn: slice in one statement, a read tool call as its
  record alone, conversation history kept between turns, lease taken only if a
  turn may run. 14.6 statements and 0.6 transactions a turn (2-vCPU Linux).
- v86: one statement a write: a call that writes runs with no transaction, its
  ids drawn while her write_seq is the slice's, its change and record one
  statement (`batched.WRITE`) gated on her write_seq and the lease, the slice it
  leaves kept; store refusals and changes WRITE does not cover go to the
  transaction (savepoint the rare path); a customer whose write lost on a fresh
  slice is sent to the transaction for `CONTENDED_SECONDS` (1 s). Measured on
  the Mac beside v85: 10.7 statements and 0.2 transactions a turn (v85 14.6,
  0.7); server CPU 2.4 / 3.2 ms a turn at 1 / 16 clients (v85 2.7 / 3.5); with
  the database 1.2 ms further off, p50 25 ms (v85 33); --hot as v85.
- Tests: 107 PostgreSQL checks where v85 had 87; SQLite's unchanged. Run on the
  Mac at v86: 263 passed, 0 failed, 2 skipped (both for the platform) with
  PostgreSQL; `run_tests.sh` all green.

## Next

v87 — **Tokens streamed from the provider** (roadmap item 1): events are per
step today; the backends do not stream. Before starting, read the roadmap in
`docs/SERVICE.md` again (it is the source of truth for the order), and the v86
section's "What it does not do" (ids one statement each; WRITE planned every
time: its generic plan is as good, PostgreSQL does not choose it).
