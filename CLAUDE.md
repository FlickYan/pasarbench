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
- `pasarbench/service/models.py` — the model registry and backends; the
  provider's transport (`Transport.post`/`.stream`), the stream's reader
  (`_Events`) and folds (`_ChatStream`, `_MessagesStream`), the mock (v87).
- `pasarbench/service/tokens.py` — a customer's own token (v88): HS256 JWTs a
  storefront signs, each key derived from `PASAR_TOKEN_SECRET` and its
  `token_keys` row (the database holds no key), `Tokens.verify` saying why it
  refuses; `create_token_key`/`revoke_token_key`.
- `pasarbench/service/erasure.py` — retention and erasure (v89):
  `erase_conversation`/`erase_customer` (one transaction, a thousand ids a
  statement; `conversation.erased` written before the other events go),
  `sweep` (fifty a transaction, a keyset through `ix_conversations_unerased`,
  run again on a deadlock), `Sweeper` (each process's thread); migration 0005
  (the columns, then the kept answers tagged in a statement of its own, the
  partial indexes CONCURRENTLY). v91: a customer's erasure closes hers in
  one transaction (her row `FOR UPDATE`, hers `erasing`, her world erased:
  `_erase_world`) and erases their text a batch at a time (`_take`: chosen
  and locked by `_choosing`, at most `CHUNK` conversations and `ROWS` rows,
  taken by id alone); `finish` (a sweep first finishes what one left);
  `world_snapshots` (`_snapshot_writers`), from which `replay.py` starts a
  customer; migration 0006 (and the digests of calls erased before it).
- `pasarbench/service/relay.py` — the outbox relay (v93): a tenant's helpdesk
  (`set_helpdesk`, its key derived from `PASAR_RELAY_SECRET` and the row,
  none kept; `check_url`, `shown`), `signature`/`verify`, `backoff`,
  `retry_after`; `Relay` (each process's thread: `claim` — chosen and locked
  `SKIP LOCKED`, then leased —, `send`, `_one` — the ticket read again
  (`_Q_NOW`), sent on the relay's own event loop under `wait_for`, its
  outcome by rowcount, the helpdesk paused (`helpdesks.failures`,
  `paused_until`) —, `_put_back`), `relay_once` (the CLI's); migration 0007.
  v94: `send` — a claim's (`BATCH` 50, `PER_TENANT` 5) tenants at once on
  the relay's loop (`_tenant`), a tenant's tickets in stages (`_stage`: a
  failed helpdesk one at a time until one is delivered; read again in one
  statement (`_Q_NOW`), sent at once, delivered written in one
  (`_Q_DELIVERED`, by RETURNING)); the statements on a thread of their own
  (`_db`), lookups on a pool of `2 * BATCH`; the lease `(STAGES + 2)`
  bounds. `app.RequestGuard` (v92): the caller from the headers and the
  body's cap before the body is read.
- `pasarbench/service/schema.py` `spend_days` (v94, migration 0008): the
  ledger summed by tenant, UTC day, model and shard (`pg_backend_pid() %
  16` on PostgreSQL, the row's id on SQLite) by a trigger (`SPEND_TRIGGER`)
  as each row is written; `costs.Q_SPENT`/`spent_today` and the usage
  report by model or day read it; a turn's lease (`pasar_spent`) and each
  step (`batched.STEP_SPENT`) say what was spent, kept as `Turn._spent`
  with its `_spent_day`.
- v95, a conversation's requests stable for its provider's prefix cache:
  a step's statement returns its message as stored (PostgreSQL's
  RETURNING, JSONB's key order) and the turn sends that on (`_step` and
  `_step_one` return `(lost, event, message)`); `models.marked`
  (`cache_control` on the system prompt and the last block for Anthropic's
  messages API; `ModelSpec.cache_marks`, by default at api.anthropic.com,
  checked by `load_models_file`), `with_writes`/`Written` (Anthropic's
  `cache_creation_input_tokens` kept: `usage_ledger.cache_write_tokens`,
  charged at `price_book.cache_write_microusd_per_mtok`, none: as input;
  `runtime._written`, `_call_event`); a tenant's policy mode
  (`tenants.policy_mode`, checked; `runtime._Q_CUSTOMER`'s subquery,
  `tenant_policy`/`set_tenant_policy`, `GET|PUT /v1/policy`, CLI `policy`
  and `create-tenant --policy-mode`); migration 0009 (columns added in
  place, dropped by `ALTER TABLE ... DROP COLUMN`).
- `pasarbench/service/limits.py` — the deployment's shared limits (v82) and a
  customer's own (v90): `customer_bucket`, `reserve` (a quarter of a tenant's
  burst its customers' tokens leave its key), `LocalRate`, `SharedRate`
  (`take_hers`: her bucket then the tenant's, one statement on PostgreSQL;
  `refusal`, `known`, `asks`, `failed`); her turns' bucket is taken in her
  lease's statement (`runtime._Q_LEASE_TURN`, `_Q_GIVE_TURN`).
- `pasarbench/service/config.py` — every `PASAR_*` setting.
- `tests/test_service.py` — the service suite.
- `scripts/load_test.py` — load test (`--statements`, `--db-latency-ms`,
  `--root`, `--concurrency`, `--turns`; `--stream` and `--provider FIRST,EACH`
  for streamed turns on a stand-in provider, v87; `--customer-tokens`: each
  worker's turns on its customer's own token, v88; `--keys`: an
  Idempotency-Key on every turn, v89; `--flood THREADS,reads|turns`, `--rate`,
  `--customer-limits`: one customer flooding beside the key's workers, v90;
  `--helpdesk MS`: the relay on, every tenant's helpdesk a stand-in answering
  after MS ms, and the tickets' delivery reported, v93; `--daily-budget USD`:
  every tenant a daily budget, v94 — without it no run had ever measured a
  budgeted turn, which ran 20 statements where 10.7; `--policy-mode`:
  every tenant's mode and the deployment's, v95; with `--provider`, the
  stand-in keeps a prefix cache in 256-character blocks and the run
  reports `provider_cache`, v95).
- `docs/SERVICE.md` — the service's design, its measurements by version, and
  the roadmap ("Not built yet, in the order they matter").
- `docs/WHAT_FAILED.md` — numbered entries (latest: #84) of what went wrong and
  how it was found and fixed.
- `README.md` — status table, one row per area, with each version's line.

## How to run things

```bash
bash run_tests.sh                       # everything, as CI runs it
python -m tests.test_service            # service suite: 540 checks on SQLite
PASAR_TEST_POSTGRES_URL=postgresql+psycopg://USER@HOST:PORT/DB \
  python -m tests.test_service          # + 465 on PostgreSQL (the DB is wiped)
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
SQLite shows 540 passed and 3 skipped (v95); the load test reads the server's CPU with
`ps` and the machine's with `host_statistics`. Numbers measured here are not
comparable with the earlier 2-vCPU Linux ones: measure the previous version
again beside the new one (`--root` on a `git archive` of its commit). A
run that starts from a copy of a big template database copies it
`CREATE DATABASE ... STRATEGY FILE_COPY` and runs `CHECKPOINT` before it
is timed: PostgreSQL 16's default writes the copy to the WAL, and its
checkpoint fell in the next run (v91: two sets of sweeps disagreed by
half). The machine is the user's and often in use: a pair of runs sees
the same machine, a set of runs may not.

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
   and saw the check fail: 20 mutants, 20 caught; v87 did so for the fixes'
   checks too, in a second review round.) Workflow agents die when the Mac
   sleeps: stop a running review (TaskStop) before it does, and resume it.
   A mutant is run on a copy of the code, by a runner that imports the
   copy: v89's scratch `one.py` imports the repository whatever directory
   it runs in, and every mutant passed until it was found (v90, #79). A
   runner judges a mutant by the failed count alone, never by a word in
   the output: v93's took "TIMEOUT" for its own timeout, and a check's
   name says `PASAR_RELAY_TIMEOUT`.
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
  deadlocks with her foreign keys' checks: #75) — but by her erasure, which
  takes `FOR UPDATE` once, its deadlocks retried: the one lock that
  conflicts with an opening's `FOR KEY SHARE` (v91, #80). An opening never
  reads her row `FOR SHARE`: her writes would hold it up.
- A statement the planner might plan as a scan gets a test that EXPLAINs it on
  a tenant among others (#74, #75); for WRITE, as a custom and a generic plan.
- Seeding a tenant ends with `ANALYZE` (WHAT_FAILED #74: plans on stale
  statistics).
- A customer's token reaches her conversations alone (`_HERS`, in the
  statements a request runs anyway: no statement more), and what it is told
  is filtered where it leaves the API (`app.to_her`, `event_to_her`,
  `conversation_to_her`): a field added to an answer, an event or a
  conversation is checked for operator words — a provider's error, an
  endpoint, a prompt — before her token can read it (#77).
- An erasure leaves ids and numbers, never what she said: a column added
  that can hold her words (a message, an argument, an error, a name the
  model wrote, a kept answer) is added to `erasure.py`'s statements and to
  `test_erasure`'s look for her marks; a key's answer names its conversation
  (#78). A column of her world that can hold her words (a name, an address,
  a reason a tool writes) is added to `_erase_world` and to
  `test_erasing_every_word` (v91).
- A batch of rows is chosen and locked in one statement (`SELECT ... LIMIT
  ... FOR UPDATE`) and taken by its ids alone in the next — never `UPDATE
  ... WHERE id IN (SELECT ... LIMIT)`, which PostgreSQL ran as a nested loop
  that never reached the LIMIT, nor with a condition the lock already
  holds, which it planned by a partial index read whole (#80). A check that
  something big finishes checks its plans and its batches too: the 66,000
  check passed at 36–58 s a run.
- A keyset is written as a range and a filter, `created_at >= a AND
  (created_at > a OR id > b)`: as an OR of two, PostgreSQL's generic plan
  read every row the index holds (#78).
- An erasure of many ids chunks them (`erasure.CHUNK`): PostgreSQL takes at
  most 65,535 parameters a statement, and psycopg's error has no SQLSTATE.
- A customer's limits are her token's alone, taken before her tenant's, and
  a token leaves the tenant's key a quarter of its burst; a tenant's refusal
  of a token is remembered apart (`TOKENS + bucket`), never as the key's (#79).
- A check of a `Retry-After` or of a wait gets a few seconds' margin: a wait
  shrinks a second for every second that passes, whatever the rate, and an
  exact value fails on a busy machine (#79).
- A loop that serves every tenant survives any one of them: a send that
  raises anything is that ticket's failure, and what the batch had not
  tried is put back (#82: a helpdesk's `Retry-After: ²` stopped every
  tenant's tickets). Digits a peer sends are `isascii() and isdigit()`;
  `str.isdigit()` takes `²`.
- What is sent is read just before it is sent, as it is then: a claim's
  copy outlived her erasure (#82). An outcome written by a statement
  gated on its claim counts only if the statement wrote (`rowcount`).
- On SQLite a statement standing alone runs in `transaction(write=True)`:
  the service's own BEGIN listener (`store.make_engine`) means an
  AUTOCOMMIT connection's writes are never committed (v93).
- A check of an order, a rotation or a cap has more than one batch's worth
  to order: two tenants of five each fill a batch of ten exactly, and
  v93's rotation and cap were never binding in any test (#82).
- A loop that serves every tenant at once runs nothing on it that can
  wait: the relay's statements run on a thread of their own and its
  lookups on a pool larger than a claim's sends — one statement waiting on
  a lock, or fifteen hung lookups, cut other tenants' sends at their bound
  and paused healthy helpdesks (#83).
- A number a turn carries between statements is of its moment: the spend
  is kept with its UTC day, and read again once the day has turned (#83).
- A check of a budget or a limit sets it at its edges — equal to what was
  spent, a call that reaches it exactly —, not far from it: every edge of
  the daily budget passed its mutants until v94 (#83). And a measurement
  covers what its runs set: no load run had a budget until v94.
- Alembic's SQLite connection commits DDL that no DML has begun a
  transaction for: a migration whose DDL must be atomic with a write
  begins with the write (0008, #83).
- What a provider is sent is what the database keeps: a message a turn
  sends on is the one its step's statement stored (JSONB keeps an
  object's keys shorter first), so that each request of a conversation
  begins, byte for byte, with the one before — a prefix cache is served by
  bytes (#84). A check of it compares every request with the one before
  across steps, turns, processes, streams and a step of several calls.
- A provider's charge that a parse folds into another (Anthropic's cache
  writes, in the prompt) is read again from its answer and kept apart
  (`cache_write_tokens`), charged at its own rate where the book has one
  (#84).
- On SQLite a migration drops a column in place (`ALTER TABLE ... DROP
  COLUMN`, SQLite 3.35+), not by a batch: a batch makes the table again
  and drops its triggers — 0008's on the ledger (0009).
- A load-test flag that sets something a tenant's own sets the
  deployment's too, so that a server before it runs the same; a run's
  label is what its server did (#84). A roadmap line is measured before it
  is built: v95's said "measured in the benchmark" of a mode never run.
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

## Where it stands (v95, delivered 2026-12-10)

- v84: one statement a step on PostgreSQL (30.8 statements a turn, from 60.7).
- v85: fewer reads a turn: slice in one statement, a read tool call as its
  record alone, conversation history kept between turns, lease taken only if a
  turn may run. 14.6 statements and 0.6 transactions a turn (2-vCPU Linux).
- v86: one statement a write (`batched.WRITE`, gated on her write_seq and the
  lease; the slice it leaves kept; contended customers to the transaction for
  `CONTENDED_SECONDS`). On the Mac beside v85: 10.7 statements and 0.2
  transactions a turn (v85 14.6, 0.7); server CPU 2.4 / 3.2 ms a turn at 1 /
  16 clients (v85 2.7 / 3.5).
- v87: tokens streamed from the provider, for SSE turns only (a turn not
  streamed sends the byte-identical request). Chat completions and Anthropic
  messages stream (not Responses); the stream is read from bytes as SSE
  (`_Events`: CR/LF/CRLF only — U+2028 raw ends no line), folded back to the
  whole answer for the backend's own `parse()`; an answer only once it says
  why it stopped (`[DONE]` alone is a cut), else ConnectionResetError
  (retried); in-stream errors mapped to the status they would be. Frames:
  `model.delta {step, attempt, text}` (no id; an attempt's first at once, then
  at most every `DELTA_SECONDS` 0.05), `model.retracted {step, attempt,
  chars}`; model.call/error gain `streamed`, `first_token_ms`, `retracted`
  (no extra statement); U+2028/2029/0085 escaped in every frame;
  `storable()` pairs surrogate halves. Measured beside v86 on the Mac: first
  text p50 1.01 s where it was 1.63 (stand-in 300,20), the turn unchanged;
  server CPU +15 ms a turn at 1 client, +3.7 at 16; at 64 clients and a piece
  every 5 ms one process does 69 turns/s where v86 did 115 (documented, not
  fixed: the roadmap's "a stream read in fewer pieces"). Not streamed:
  unchanged.
- v88: a customer's own token. A storefront signs an HS256 JWT (`sub`, `aud`
  "pasarbench", `exp` at most `PASAR_TOKEN_MAX_SECONDS`, `kid`) with a token
  key the service derives from `PASAR_TOKEN_SECRET` and its `token_keys` row
  (migration 0004, which also indexes a customer's conversations,
  CONCURRENTLY); her client gets her conversations alone (another's 404),
  opened on the model and market signed for; ledger, audit log and system
  prompt 403; a failed provider's words and `base_url`/`extra_body` not shown
  her (`app.to_her` and siblings); her Idempotency-Keys stored as
  `\x1e{user}\x1f{key}`; 401 `invalid-token` with a `reason`; CORS opt-in
  (`PASAR_CORS_ORIGINS`). Measured beside v87 on the Mac: unchanged on the
  key (10.7 / 10.8 statements a turn, CPU 2.3 / 3.2 ms at 1 / 16 clients);
  a token's turn the same statements as the key's, a token verified in 6 µs.
  Three reviews (correctness, security, mutation): 13 defects fixed, 42
  surviving mutants → 35 caught, 6 equivalent, 1 needing a test clock;
  WHAT_FAILED #77.
- v89: retention and erasure (`erasure.py`, migration 0005). A storefront
  erases a conversation (`POST /v1/conversations/{id}/erase`) or every one
  of a customer's (`/v1/customers/{user_id}/erase`; all or none, 409 while
  a turn holds one); a tenant's period (`PUT /v1/retention`, or
  `PASAR_RETENTION_DAYS`) erases a conversation that many days after its
  last turn or closing, each process sweeping every
  `PASAR_RETENTION_SWEEP_SECONDS` (an hour; 0: `gc` does). Messages,
  events (one `conversation.erased` left), tools' arguments, errors, call
  ids, a made-up tool name (`unknown`) and the kept answers of its keys
  (tagged with their conversation; 0005 tags those kept before it, in a
  statement after the columns commit) go; ids, counts, cost and the ledger
  stay; the commerce world stays (v91 erases it). SQLite `secure_delete`
  on. Replay leaves out a customer with an erased write. Measured beside
  v88 on the Mac: a turn unchanged (10.7 / 10.8 statements, CPU 2.4 / 3.2
  ms at 1 / 16 clients; with a key each turn 17.7 / 17.8); a sweep alone
  1,097–1,373 conversations a second, not paced: beside one client's turns
  it took a third of their rate while it ran (16 clients: a median 7.5%, on
  a machine in use). A customer of 66,000 one-message conversations erased
  in 2.0 s; the API's erasure is one transaction within `PASAR_DB_TIMEOUT`
  (60,000 conversations with 1.2M messages was past it), the CLI's has no
  bound. Three reviews in two passes (privacy, correctness, mutation);
  WHAT_FAILED #78.
- v90: a customer's own limits (`limits.py`). On her own token: her
  requests (`PASAR_CUSTOMER_RATE`/`_BURST`, 2/s, 20) taken before the
  tenant's — one statement on PostgreSQL, a request refused for her takes
  nothing of the tenant's; her turns (`PASAR_CUSTOMER_TURNS_HOUR`/`_BURST`,
  60/h, 5) taken in her lease's statement on PostgreSQL, a refused turn's
  lease given back, a turn whose model was withdrawn given back its turn;
  429s say `scope` customer or tenant, a token not told the tenant's rate;
  the tenant's key keeps a quarter of its burst no token takes (after the
  abuse review: 5 accounts at their own limits took the whole rate). Her
  buckets `\x1e{r|t}\x1f{tenant}\x1f{user}` (a digest past 128), forgotten
  by the heartbeat an hour unwritten; no migration. `sniffio` in the
  requirements (httpcore's look 41–43 µs → 0.45–0.68); `run_tests.sh`
  prefers `.venv`. Measured beside v89 on the Mac while a training job of
  the user's ran (a turn's CPU about five times v89's numbers; runs noisy):
  the same statements a turn (10.7 / 10.8; on a token too), CPU within the
  ranges; one customer flooding reads was answered 1,137 times and the
  key's clients refused a third in v89, 43 times and none in v90; flooding
  turns 402 → 5; a refusal still costs ~1 ms of server CPU there (a turn
  11). Three reviews (correctness, abuse, mutation): 4 + 2 defects fixed,
  114 mutants → 40 passed → 37 caught, 3 equivalent; WHAT_FAILED #79.
- v91: erasing a customer's world (`erasure.py`, migration 0006). Her
  name, email, phone, verification digits, addresses, card digits and the
  reasons tools wrote (refunds, returns, escalations, seller messages,
  credit grants, vouchers, and the tickets quoting them, found by
  `outbox.user_id` or, written by a v90 process, by payload) replaced,
  not deleted; `customers.erased_at`, no conversation opened for her after
  (409 `customer-erased`). Her conversations closed in one transaction
  (her row `FOR UPDATE`; an opening reads it `FOR KEY SHARE`), their text
  erased after a batch at a time (`CHUNK` 1000, `ROWS` 20,000; chosen and
  locked, then taken by id alone); a sweep finishes what one left. Every
  erased call's result digest emptied (0006: those erased before it too).
  `world_snapshots`: her world as an erasure of a write of hers left it,
  from which replay starts her. Measured beside v90 on the Mac (in use):
  a turn unchanged (10.7 / 10.8 statements, CPU 2.3 / 3.3 ms at 1 / 16
  clients); a customer of 40,000 conversations and 2.52M messages erased
  in 59–74 s with no transaction over 2.4 s, where v90 failed all three
  big customers within 10 s; a sweep runs one statement a batch more
  (~5% of its statement time), rates noisy; replay starts the 16
  customers v90 left out. Reviews: privacy, correctness, mutation (118
  mutants, 19 gaps given checks), then a second review of the fixes (the
  take read every erasing row each batch, 97 s of 103; old digests; a
  list scan; the metric); WHAT_FAILED #80.
- v92 (built outside these sessions, merged as PR 1 without review,
  measurement or docs; reviewed, fixed, measured and documented in v93):
  `app.RequestGuard` checks the caller from the headers before the body is
  read and caps the body (`PASAR_MAX_BODY_BYTES`, 131,072 — v92's 65,536
  refused the API's own longest message, 8,000 emoji as `json.dumps`
  writes them, 96,015 bytes); `PASAR_STREAM_COALESCE_MS` (0: off) reads a
  stream once an interval after its first text. 19 MiB with no key, a wrong
  one or past the cap answered in under a millisecond, none read (v91 read
  it all, 20–25 ms); a turn the same statements, CPU the same or +0.1 ms,
  v92's median 3–8% under v91's in two sets (ranges overlapping in all
  but one); 64 streams at 25 ms 115.8 turns/s where 99.1. The same commit
  added an RL engine (`pasarbench/rl`, `scripts/train_*`), not reviewed
  here. WHAT_FAILED #81.
- v93: an outbox relay (`relay.py`, migration 0007). A tenant's helpdesk
  (`PUT /v1/admin/tenants/{id}/helpdesk`, CLI `helpdesk`), https or
  loopback, shown as its origin, its key derived from `PASAR_RELAY_SECRET`
  and shown once; each process's relay (`PASAR_RELAY_SECONDS` 2; 0: CLI
  `relay` from a scheduler) claims ten (five a tenant, tenants in turn,
  `SKIP LOCKED`), leases them (11 bounds), sends each signed
  (`Pasar-Signature`, HMAC over t and the body; receivers drop repeats by
  the body's `event_id`), read again just before; retried 10 s doubled to
  an hour, `PASAR_RELAY_ATTEMPTS` 24 then given up on, listed
  (`?failed=true`) and sent again by `outbox/retry`; a helpdesk that fails
  waits on its own (`failures`, `paused_until`); her erasure writes a
  `customer.erased` notice due a minute past any lease of hers. Measured
  beside v92 on the Mac: a turn unchanged (10.7 / 10.8 statements, CPU 2.3
  / 3.2 ms at 1 / 16 clients); relay on: +0.2 / +0.1 ms a turn, 163,000
  tickets each delivered once; one process 1,345–1,396 tickets/s to a
  helpdesk at once, 38 to one 20 ms away (sends one at a time — the
  roadmap's item 1), three processes three times as many; a claim 1.4 ms
  among 1,000 helpdesk tenants, 5.0 among 5,000. Reviews: security (6),
  correctness (12, 4 documented as bounds), mutation (156 mutants, 60
  passed: 51 gaps all given checks, 9 equivalent; the fixes' 21 mutants,
  2 more given checks); WHAT_FAILED #82.
- v94: what grew with the data (the user's "x200" ask: find what is slow
  and rewrite it). Every endpoint timed: a request is within a few round
  trips of its floor (a turn 2.6 ms, 2.3 of CPU) — no 200x there, said
  so. What grew: a daily budget summed the tenant's day before every turn
  and step, each step's sum a connection of its own (20 statements a turn
  where 10.7 — no load run had ever set a budget); the usage report summed
  the ledger; the relay sent one at a time. Now `spend_days` (migration
  0008: a trigger sums each ledger row by tenant, UTC day, model and
  shard; 0008 locks the ledger, sums it, one transaction — on SQLite the
  sum before the trigger), the spend said by the lease's and each step's
  own statements on PostgreSQL (`pasar_spent`, `STEP_SPENT`; kept with its
  day), the relay's claim of 50 sent at once (tenants at once, a failed
  helpdesk one at a time until one is delivered; statements on a thread
  of their own, lookups on a pool of 100). Measured beside v93 on the Mac:
  a budgeted turn at a million ledger rows that day 3.7 ms where 164.5,
  the read 3 µs where 40 ms; budgeted turns 194 / 393 a second at 1 / 16
  clients where 122 / 292, 10.7 statements where 20; a turn without a
  budget unchanged (10.7 / 10.8, CPU 2.3 / 3.2–3.3 ms); usage report 1.1
  ms where 51; relay 678–692 tickets/s to twenty helpdesks 20 ms away
  where 34–38, 134–142 to one, and to helpdesks that answer at once 7%
  fewer (1,296–1,306 where 1,390–1,402; CPU +22–26%); the trigger 6 µs a
  ledger row; 0008 0.66 s for a million rows (writers wait). Not changed:
  replay, usage by conversation. Reviews: correctness (7: a statement on
  the relay's loop cutting another tenant's sends, hung lookups, 0008
  counting twice on SQLite, midnight, a failed helpdesk sent four, ready
  before migrate; one call more past a budget than v93 documented),
  mutation (146 mutants: 101 caught, 10 equivalent, 35 gaps — every
  budget edge among them — all given checks in `test_v94_gaps`; the
  fixes' 7 mutants caught); WHAT_FAILED #83.
- v95: a conversation's prefix kept for its provider's cache (roadmap
  item 1, measured first: three parts of its line were not so). The
  keys were already sent (`x-grok-conv-id`, `x-opencode-session`, since
  v81's backends); JIT had never been run in the benchmark (19,401
  episodes preload, 4,599 preload-named, none jit); Claude through
  OpenCode Go had 0.9% of its prompt tokens cached where the other
  eleven models had 56–88% (Anthropic caches only what is marked; the
  unit economics had priced it at nine in ten: $0.0037 a conversation,
  not $0.00095). Built: a call sent on as stored — on PostgreSQL JSONB
  gave nine of the twenty tools' arguments back in another order from
  the turn after, breaking the prefix (WHAT_FAILED #84); Claude's
  requests marked (`cache_marks`, default at api.anthropic.com, set in
  the example for Go: not tried against a provider — no key tested);
  cache writes kept and charged at the price's write rate (after the
  review: 13–20% under the bill); a tenant's policy mode (`/v1/policy`,
  migration 0009, checked). Measured beside v94 on the Mac: the stand-in
  provider's cache left 5–8% fewer characters a turn unserved (1,718
  where 1,860 at 4 clients; 1,948 where 2,055 at 16); jit sends a third
  less a turn (49,714 characters where 75,150), unserved the same; a
  turn unchanged (10.7 / 10.8 statements, CPU 2.4 / 3.4 ms at 1 / 16
  clients). Reviews: correctness (3: cache writes, the load test's mode
  label, a mode unchecked), mutation (145 mutants: 102 caught, 17
  equivalent, 26 gaps all given checks in `test_v95_gaps`; the fixes' 21
  mutants caught); WHAT_FAILED #84.
- Tests: SQLite 540 passed, 3 skipped; with PostgreSQL 1005 passed, 0
  failed, 2 skipped (both for the platform); pyflakes 42 (as v89).
- Decided by the user (v90): `cryptography` not added — tokens stay HS256
  with derived keys; asymmetric keys are the roadmap's item 7.

## Next

v96 — **Prices by the hour** (roadmap item 1): DeepSeek's peak and
off-peak rates, where the price book holds one rate a model and a date
(the peak), so a conversation run off-peak is charged above its bill.
Before starting, read the roadmap in `docs/SERVICE.md` again (it is the
source of truth for the order), and v95's "What it does not do" (a new
customer's first request served the tools alone — the prompt names her
before the policy; jit never scored; OpenCode Go's handling of the marks
and its write rate unmeasured; Anthropic's five-minute cache not kept
warm; no OpenAI `prompt_cache_key`). Item 2 (the prompt moved, jit
scored) is a benchmark run with a key: the user's to make. A load run
that measures a turn sets what a paying tenant would set — a budget
among them (`--daily-budget`).
