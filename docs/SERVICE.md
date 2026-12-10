# The agent service

The benchmark measures a customer-service agent; `pasarbench/service` runs it
for real customers. A storefront's backend opens a conversation for one of its
customers, posts her messages, and gets the agent's replies — whole, or as
Server-Sent Events while the turn runs. Underneath: the benchmark's own tools,
policy, system prompt and model backends, unchanged, over a SQL database
(PostgreSQL, or SQLite for one machine), with every tool call one short locked
transaction — on PostgreSQL one statement — recorded so that it can be run
again and must come out the same.

What holds it together, and how each claim is checked:

- **What the benchmark scores is what the service runs.** Every one of the 313
  reference solutions, sent through the HTTP API, passes its task — and leaves
  the world and the action log exactly as the benchmark's own episode leaves
  them, on SQLite and on PostgreSQL (`tests/test_service.py`, parity).
- **Money cannot leave twice.** Eight concurrent refunds of 30% of one order:
  three paid, five refused, on both databases. Without the customer's lock, two
  raced refunds of 60% both pass — 19,500 paid back on a 16,250 order — which is
  what the lock is for (PostgreSQL; the tests race it both ways).
- **Every tool call can be run again.** The audit log holds what each call read,
  who was verified, the ids it was given and what it changed; replay rebuilds
  the starting world from its name and re-runs every call, which must answer and
  change exactly what it did. It does — 1,926 calls made by 64 concurrent
  clients, in the largest load run — and a row edited behind the service's back
  is found.
- **A turn never ends in silence, and stops when its budget is spent.** A
  failing provider, a spent budget or a cap ends the turn with a fallback reply;
  every model call is charged in the ledger, in exact integer picodollars.
- **The model is an untrusted client.** Its arguments pass the tools' checks,
  the platform's guards (money, isolation, values) and the database's own rules;
  whatever fails is answered as a refusal, and the turn goes on.
- **A real model sees what the benchmark shows it.** The system prompt and the
  tool schemas, byte for byte, on all 313 tasks; and the benchmark's own
  episodes run through the API — a real model as the agent, the benchmark's
  simulated customer — are traced in the benchmark's format, so its tools
  re-score them and its comparisons read them (`scripts/service_sweep.py`,
  [below](#with-a-real-model)). Run with deepseek-flash and deepseek-v4-pro,
  116 and 100 of 117 conversations passed through the service, against 117
  and 93 in their recordings: no difference the sign test resolves. The service
  took 18 ms of a turn at the median, under 1% of it, and a conversation cost
  $0.0015 and $0.0052.
- **It knows where its CPU goes.** A turn of the load test costs the server 19
  ms of CPU, three fifths less than in v79, and one process does 42 turns a
  second on two shared cores where it did 19 — the same turns, replayed
  identically ([below](#where-a-turns-cpu-went-v80)). What was cut was found
  with a sampler of the service's own that an operator runs on a live process
  (`GET /v1/admin/profile`), checked against threads whose CPU is known.
- **A turn waiting on its model holds no thread.** A thousand customers
  waiting on a ten-second model at once are served on 94 threads and 179 MB,
  where v80 needed 1,984 threads and 261 MB, at the same throughput and with
  shorter turns ([below](#turns-that-wait-without-a-thread-v81)).
- **One limit for the deployment.** Two servers in front of a provider that
  takes 8 calls at once: with each limit a process's own, as through v81, they
  had 16 in flight, the provider refused 59–61% of their calls, and under a
  third of the turns were answered; with the limits shared through the
  database (v82), never more than 8, nothing refused, every turn answered —
  6.4–6.5 a second against 3.9–4.2 ([below](#one-limit-for-the-deployment-v82)). A
  tenant's rate holds whichever server it reaches, and a provider failing for
  one server is not called from the other 11–16 ms on.
- **A database that stops answering is answered for.** Stopped for 30 s under
  load, v82 held every request until it came back — 123 of them waiting by
  then, on up to 108 threads — and its readiness probe waited with them, then
  said ready. v83 answers each 503 within its 10 s timeout, and at once once
  it has seen the database silent — a new customer in 0.06 s at the median —
  says 503 on `/readyz` within 2 s, and serves every client again within
  1.5 s of the database's return ([below](#a-database-that-goes-silent-v83)).
- **One statement a step.** On PostgreSQL a model call's step — its ledger
  row, the conversation's counters and lease, the message, its event — is one
  statement now, as are a tool call's record and a turn's start and end: a
  turn makes 30.8 round trips to the database where it made 60.7, costs the
  server 19 ms of CPU where it cost 24–26, and is answered in 37 ms at the
  median where it took 46; with the database 1.4 ms further off, in 86 ms
  where it took 144 ([below](#one-statement-a-step-v84)).
- **Fewer reads a turn.** On PostgreSQL a turn no longer reads back what its
  process already has: a customer's slice is one statement where it was
  eleven, a call that only reads is its record alone — written only while her
  world is still the one it read — and a conversation is kept from its last
  turn on the process while its counters say no one has written to it since:
  14.6 round trips a turn where v84 made 30.8, in 0.6 transactions where it
  had 4.2, the server's CPU 13–19% less; with the database 1.4 ms further off,
  a turn is answered in 57 ms where it took 88
  ([below](#fewer-reads-a-turn-v85)).
- **One statement a write.** On PostgreSQL a tool call that changes the
  customer's world has no transaction either: it runs on her slice as a read
  does, and its change and its record are one statement — her row locked as
  it begins, written only if her world and the lease are as the call found
  them, else run again — and the slice it leaves is kept: 10.7 round trips a
  turn where v85 made 14.6, in 0.2 transactions where it had 0.7, the
  server's CPU 9–11% less, and with the database 1.2 ms further off a turn
  in 25 ms where it took 33; on one customer every client writes for, as
  v85 ([below](#one-statement-a-write-v86)).
- **Tokens as the model says them.** A turn asked for as a stream gets its
  model's text as the provider streams it — a frame at most every 50 ms — and
  the pieces are put back together as the whole answer was, so what is stored,
  charged and replayed is what it was: on a stand-in provider whose turns take
  1.6 s, the customer read the reply's first text at 1.01 s where it was
  1.63, the turn ending when it did; a turn not asked for as a stream sends
  what it sent before. Each piece costs the server CPU — 3.7 ms a turn more at
  sixteen clients — and 64 streams of a fast provider are more than one
  process reads in time ([below](#tokens-streamed-from-the-provider-v87)).
- **A customer's own token.** A storefront can sign a token for a customer it
  has signed in — a JWT, HS256, with a key the service derives again from a
  deployment secret and does not keep — and her own browser or app talks to
  the service with it: her conversations alone, another customer's a 404 as
  another tenant's is, opened on the model and in the market the storefront
  signed for; the ledger, the audit log and the system prompt stay the
  storefront's, and a failed provider's words and where her model is served
  from are not shown her. A turn on her token runs as many statements as one
  on the storefront's key, and a token is verified in 6 µs
  ([below](#a-customers-own-token-v88)).
- **What a customer said can be erased.** A storefront erases one
  conversation, or every one of a customer's, all or none; a tenant's
  period erases a conversation that many days after its last turn, each
  process sweeping a batch at a time through an index of what is left. Her
  messages, events, tools' arguments and errors and the answers kept for
  retries go; ids, counts, cost and the ledger stay. A turn is never erased
  under, and a kept answer never comes back. A turn costs what it did (10.7
  statements); a sweep alone erased 1,097–1,373 conversations a second, and
  takes from the turns beside it while it runs
  ([below](#retention-and-erasure-v89)).
- **One customer is not every customer.** On her own token a customer has
  limits of her own — 2 requests a second, 60 turns an hour — taken before
  her storefront's, and the storefront's key keeps a quarter of its burst
  that no token takes. One customer flooding the API was answered 1,137
  times in v89 and the storefront's own clients refused a third of their
  requests; in v90 she was answered 43 times and they never; flooding it
  with turns, she ran 402 of them where she now runs 5. A turn costs the
  statements it did; her refusals still cost the server about 1 ms of CPU
  each ([below](#a-customers-own-limits-v90)).
- **A customer forgotten, her world too.** Her erasure takes her name,
  email and phone, her addresses and card digits, and the reasons tools
  wrote for her — replaced, so that the tools and replay still run — and
  replay starts her from her world as it was left, where it left her out.
  Her conversations are closed in one short transaction and their text
  erased a batch at a time: a customer of 40,000 conversations and 2.5
  million messages, past a request's bound in v90, is erased with no
  transaction over 2.4 s. A turn costs the statements it did
  ([below](#erasing-a-customers-world-v91)).
- **A refusal costs what its headers cost.** The caller is checked from a
  request's headers before its body is read, and a body past 128 KiB is
  refused by its length: 19 MiB with no key, a wrong one or past the cap,
  read whole by v91 in 20–25 ms, is answered in under a millisecond, none
  of it read (v92, [below](#a-body-bounded-before-it-is-read-v92)).
- **A ticket reaches the helpdesk.** Each process's relay sends a tenant's
  tickets to its helpdesk, signed, and tries again — 10 s doubled to an
  hour, a helpdesk that fails waiting on its own — then gives up and lists
  them; her erasure sends the helpdesk a notice naming hers, and a ticket
  sent after it is sent erased. 163,000 tickets measured, each delivered
  once; a turn costs the statements it did; one process sends one ticket at
  a time, 38 a second to a helpdesk 20 ms away
  ([below](#an-outbox-relay-v93)).
- **What grew with the data, read where it is kept.** A tenant's daily
  budget is checked from its ledger summed by day — by a trigger, as each
  row is written — where the day's ledger was summed before every turn and
  every step: with a million rows that day a turn takes 3.7 ms where it
  took 164, the read itself 3 µs where it took 40 ms, and a turn with a
  budget runs the statements of one without (10.7, where it ran 20); the
  usage report 1.1 ms where 51. The relay sends a claim's tickets at once:
  678–692 a second to twenty helpdesks 20 ms away, where it sent 34–38 (v94,
  [below](#what-grew-with-the-data-v94)).
- **A conversation's prefix kept for its provider's cache.** Every request
  of a conversation begins, byte for byte, with the request before it — on
  PostgreSQL a tool call's arguments came back from JSONB in another order
  from the turn after it, and a provider's prefix cache served nothing past
  them. Claude's requests are marked for Anthropic's cache, which serves
  nothing unmarked (the benchmark's runs of Claude had 0.9% of their prompt
  tokens cached, its other models 56–88%), and what a provider writes to
  its cache is charged at its own rate. A tenant chooses its own policy
  mode — preload, preload-named or jit, which the benchmark has never run
  (v95, [below](#a-conversations-prefix-kept-for-its-providers-cache-v95)).

An independent review of the service before release reported thirteen defects
— a model's bad arguments could crash a turn, a key could be freed after its
turn had written, PostgreSQL returned rows in another order — twelve reproduced
with a script, the thirteenth with two local servers. Its second pass, over the
fixes, found three more that the fixes had made, and NUL characters on
PostgreSQL. Each is fixed and pinned by a test ([WHAT_FAILED](WHAT_FAILED.md)
#59–#66). The review of v82's shared limits reproduced seven more — what they
did when the database was not migrated, not answering or busy behind a
writer — and its second and third passes, over the fixes, one each that a fix
had made; each is fixed and tested before release (#71). The review of v83's
bounded waits reproduced eight — a restart that kept the service refusing
requests for a pool's worth of seconds, a trial that never ended, a key and a
lease held for a minute after a 503, a connection limit and a busy pool each
taken for a database that does not answer — each fixed and tested before
release (#72). The review of v84's one-statement writes found seven — a turn
whose end was written and whose answer was lost run again under its key, a
tool call whose lease was taken mid-call answered 500, inserts made without
the lease and rolled back, and four in how it was measured — each fixed
before release (#73). The review of v85's kept data found three — requests on
a conversation refused told that a turn was running, conversations kept that
held ten times their budget, a test switch that could not fail a test — and
where the load test had found a slice planned as a scan of its tenant before
the statistics counted it, a shape of the fix that still was: each fixed and
tested before release (#74). The review of v86's one-statement writes
reproduced seven — the customer's lock deadlocking with her foreign keys'
checks, a deadlock answered as a failed call, a customer's contended writes
each run three times, the statement's updates planned as scans of her tenant,
new ids drawn by a call run again, a database error shown to the model as a
tool's answer (v85's too), nine checks no test made — each fixed and tested
before release, each test shown to fail with its defect put back (#75). The
review of v87's streamed tokens reproduced eighteen, and twelve gaps in its
tests that 41 mutants passed — a reply holding U+2028 failing its turn and,
five times over, its provider's breaker, a stream cut short kept as the
answer, a 200 that was not a stream an empty reply, an emoji in two halves
failing the turn uncharged — and its second pass, over the fixes, eleven
more, and 24 mutants its checks let pass; each fixed and tested before
release but one, measured instead: 64 streams at once on a fast provider are
more than one process reads in time (#76). The reviews of v88's customer
tokens reproduced thirteen — a customer reading her operator's provider
errors and model endpoints, the storefront's Idempotency-Keys changed under
it, her list a scan of her tenant's conversations, a lifetime check `nan`
turned off, a migration that could not be run again — and 42 mutants its
checks let pass, 35 of them caught now (six of the rest no check can tell
from the code); writing one of those checks found the CLI taking the key as
an argument after all. Each is fixed and tested before release (#77). The
reviews of v89's erasure, in two passes, reproduced answers kept before its
migration that an erasure did not reach and a retry gave back, a tool's name
the model made up kept, an erased conversation's event a reader on SQLite
never saw, a customer of more than 65,535 conversations who could not be
erased, a sweep that deadlocked with a customer's erasure and was not run
again, and — made by a fix — a migration that held three tables while it
tagged a day's answers; and mutants its checks let pass, 27 of which have a
check now. Each is fixed and tested before release, or, where it is a bound,
documented (#78). The reviews of v90's customer limits reproduced five
accounts flooding at their own limits taking the whole of their
storefront's rate — its own backend's requests refused with the rest —
and the storefront's rate told to a customer's token; a refused turn's
conversation held locked for a minute when the read of her wait failed;
a missing `rate_limits` failing every turn on a token; a turn whose model
was withdrawn spending one of hers, on PostgreSQL alone; a tenant's burst
of 0 refusing its key and letting its customers through; and 40 mutants
its checks let pass, 37 of them caught now. Each is fixed and tested
before release (#79). The reviews of v91's erasure of her world found a
batch that was not one — PostgreSQL ran it as a nested loop that took
them all, a customer of 16,000 conversations past a request's bound and
every sweep after failing — and, made by its fix, a take that read every
erasing conversation each batch (97 s of a 120,000-conversation erasure's
103); a result digest that gave a card's last four digits back in 0.1 s,
and the digests of calls erased before v91, which still did; a 200 with
her text still there, behind a sweep's batch; her world erased once,
though a process before v91 could write it again; tickets naming no one;
and 19 mutants its checks let pass, each with a check now. Each is fixed
and tested before release (#80). v92 came without a review, a measurement
or its documentation; v93's reviews took it with the relay, and found its
cap refusing the API's own longest message — 8,000 emoji, 96,015 bytes —
and checks a revoked key's expiry, a cap of none and a body refused as it
streams could have been broken past (#81). In the relay they reproduced a
helpdesk's `Retry-After: ²` that stopped every tenant's tickets behind it
for good, her words sent after her erasure had answered, a helpdesk that
was down sent 80 tickets a second, a send that outlived its lease and was
sent again by another relay, an erasure and a put-back that deadlocked,
and 51 gaps in its checks, the rotation and the cap among them, which no
test had ever made binding; each is fixed or, where it is a bound,
documented, and each gap has a check that fails with its mutant (#82).
In v94's they reproduced a relay statement that waited on her erasure's
lock and stopped every tenant's sends — a healthy helpdesk's ticket cut at
its bound, sent twice and its helpdesk paused —, hung name lookups that
starved a healthy helpdesk of threads, a migration that counted rows twice
on SQLite, a turn stopped at midnight on yesterday's spend, a helpdesk
that was down sent four at once, a process answering ready on a database
it failed every turn on, and 35 gaps in the checks, a daily budget's every
edge among them (#83). In v95's they reproduced a cache write charged as
input — 13–20% under what Anthropic bills —, a load-test mode a server
before it did not take, a mode the database took and no opening could,
and 26 gaps in the checks, a step of two calls and a deployment not in
preload among them (#84).

```
pip install -r requirements-service.txt      # the benchmark itself still needs nothing
python -m tests.test_service                 # 540 checks on SQLite; PASAR_TEST_POSTGRES_URL, 465 more
python scripts/service_sweep.py --self-test  # the real-model kit on a stand-in provider: no key
```

---

## Run it

**On one machine, SQLite:**

```bash
pip install -r requirements-service.txt
export PASAR_DATABASE_URL=sqlite:///data/pasar.db
python -m pasarbench.service migrate
python -m pasarbench.service create-tenant acme --name "Acme Mart" --world demo
#   API key key_3f2a... -- shown once, keep it:
#   psk_...
python -m pasarbench.service serve --port 8000          # http://127.0.0.1:8000/docs
```

**PostgreSQL, in containers:**

```bash
docker compose -f deploy/compose.yaml up --build        # PostgreSQL 16, migrate, the API
docker compose -f deploy/compose.yaml run --rm api create-tenant acme --name "Acme Mart"
```

**The published image** (Docker Hub, once CI publishes it:
[below](#the-image-on-docker-hub)). Its entrypoint is the CLI above; with no
command, it serves. SQLite in a volume, to try it:

```bash
IMAGE=<Docker Hub user>/pasarbench-service
docker run --rm -v pasar-data:/app/data $IMAGE migrate
docker run --rm -v pasar-data:/app/data $IMAGE create-tenant acme --name "Acme Mart"
docker run -d --name pasar -v pasar-data:/app/data -p 127.0.0.1:8000:8000 $IMAGE
```

For PostgreSQL, give each `docker run` `-e PASAR_DATABASE_URL=postgresql+psycopg://...`.

The compose file lives in `deploy/` on purpose: Compose fills `${...}` from a
`.env` beside its file, and the repo root's `.env` holds the benchmark's API
keys. With the file in `deploy/`, a key reaches the service only when the shell
running compose has it set, and only the variables the file names
(`DEEPSEEK_API_KEY`, `OPENCODE_API_KEY`); the image is built without any
`.env` (`.dockerignore`). The API listens on 127.0.0.1 only.

**A conversation:**

```bash
KEY=psk_...
J=(-H "Authorization: Bearer $KEY" -H "Content-Type: application/json")
curl -s localhost:8000/v1/conversations "${J[@]}" -H "Idempotency-Key: open-7f3" \
     -d '{"user_id": "U002"}'           # "market": "ID" if she shops on another site
#  {"conversation_id": "cv_2c8a...", "model": "mock", "provenance": {"prompt_digest": ...}, ...}

curl -s localhost:8000/v1/conversations/cv_2c8a.../messages "${J[@]}" -H "Idempotency-Key: msg-1" \
     -d '{"content": "Please cancel O1002, last digits 4567"}'
#  {"reply": "Thank you, you're verified. Order O1002 is processing (total SGD 129.00).
#   I've cancelled order O1002. ...", "stop_reason": "replied",
#   "tool_calls": [{"tool": "verify_identity", ...}, {"tool": "get_order", ...},
#                  {"tool": "cancel_order", ...}], "usage": {...}, "cost_usd": "$0.00...", ...}

curl -sN "localhost:8000/v1/conversations/cv_2c8a.../messages?stream=true" "${J[@]}" \
     -d '{"content": "Where is it now?"}'
#  id: 41
#  event: turn.started
#  ...
#  event: tool.result
#  data: {"step": 1, "tool": "get_shipment", "ok": true, ...}
#  ...
#  event: turn.completed
```

`mock` is the service's own agent (`models.py`): rules, not a model — it reads
the message for an order id, four digits and what is asked, calls the tools a
careful agent would in the order the policy wants, and answers from what they
returned. It needs no key and gives the same answer to the same conversation,
which is what load tests and demos need. `scripted:<task_id>` replays a task's
reference solution. Real models — `deepseek-v4-pro` and `deepseek-flash` built
in, more in a JSON file (`deploy/models.example.json`, `PASAR_MODELS_FILE`) —
are offered only when named in `PASAR_MODELS` and only with their provider's
key on the server, read from that provider's own variables and sent nowhere
else.

**A customer's own token** (v88). The API key is the storefront's backend's:
it reaches every customer's conversations. A customer's browser or app is
given a token instead, which reaches hers alone. The deployment holds a
secret its token keys are derived from, the same on every process; a tenant
gets a token key, and its storefront signs with it:

```bash
export PASAR_TOKEN_SECRET=...       # 32 characters at least; in the environment, never a file
python -m pasarbench.service create-token-key acme
#   token key tk_5c1e... -- shown once, keep it; its storefront signs its customers'
#   tokens with it (HS256, kid tk_5c1e...):
#   pst_...
```

For a customer it has signed in, the storefront signs a JWT — any library's
HS256, the key as its secret, e.g. PyJWT's
`jwt.encode({"sub": "U002", "aud": "pasarbench", "exp": now + 600}, key,
algorithm="HS256", headers={"kid": "tk_5c1e..."})`; `python -m
pasarbench.service customer-token --key-id tk_... --user U002` signs one the
same way, with the key from `PASAR_TOKEN_KEY`, to try it. Her client sends it
as the key is sent:

```bash
T=eyJhbGciOiJIUzI1NiIs...
curl -s localhost:8000/v1/conversations -H "Authorization: Bearer $T" \
     -H "Content-Type: application/json" -d '{}'            # hers: no user_id to give
```

**What customers said, erased** (v89). A tenant keeps its conversations' text
for a period of its own (or the deployment's `PASAR_RETENTION_DAYS`) after
their last turn, and erases a conversation, or every one of a customer's —
and her world's personal fields (v91) — when asked, with its key, not her
token:

```bash
curl -s -X PUT localhost:8000/v1/retention "${J[@]}" -d '{"days": 90}'
#  {"days": 90, "deployment_days": null, "effective_days": 90, "sweep_seconds": 3600.0}
curl -s -X POST localhost:8000/v1/customers/U002/erase "${J[@]}"
#  {"user_id": "U002", "erased": ["cv_2c8a...", ...], "world": true}
#                                    a turn running in one: 409, none; opened for her after: 409
python -m pasarbench.service erase-customer acme U002      # the same, from the shell
```

**The policy, a tenant's own way** (v95). In the agent's prompt
(`preload`, the default), with the tools it names (`preload-named`), or
looked up as the agent needs it (`jit` — never run in the benchmark);
conversations opened after a change open in it:

```bash
curl -s -X PUT localhost:8000/v1/policy "${J[@]}" -d '{"policy_mode": "jit"}'
#  {"policy_mode": "jit", "deployment_mode": "preload", "effective_mode": "jit"}
python -m pasarbench.service policy acme default             # the deployment's again
```

**Tickets to a helpdesk** (v93). A tenant's escalations are delivered to its
helpdesk by every process's relay, signed with a key derived from the
deployment's secret, the same on every process:

```bash
export PASAR_RELAY_SECRET=...       # 32 characters at least; in the environment, never a file
python -m pasarbench.service helpdesk acme --url https://desk.example/hooks/pasar
#   acme: tickets to https://desk.example/..., signed with key hd_3f2a... -- shown
#   once, give it to the helpdesk:
#   phk_...   (it checks Pasar-Signature: k=hd_3f2a...,t=...,v1=HMAC-SHA256 of t.body)
python -m pasarbench.service helpdesk acme          # its failures, wait, waiting and failed
curl -s "localhost:8000/v1/admin/outbox?failed=true" -H "Authorization: Bearer $OP"
```

A receiver verifies the signature over the body as it came
(`pasarbench.service.relay.verify`), and drops a repeat by the body's
`event_id`. A tenant with no helpdesk is polled, as before.

---

## How a turn runs

```
POST /v1/conversations/{id}/messages
  │  Bearer key ─▶ tenant           (SHA-256 lookup, cached 30 s)        401
  │     or her token ─▶ tenant, her (HS256; its key derived, cached 30 s:  401
  │        v88) — another customer's conversation not found               404
  │     (both from the headers, before the body is read: v92)
  │  the body: past PASAR_MAX_BODY_BYTES by its length, or as it comes    413
  │  token buckets: hers (v90), then the tenant's                         429 Retry-After
  │  Idempotency-Key: seen? ─▶ the stored answer, byte for byte           (replayed)
  ▼
Runtime.abegin_turn
  │  admission: at most PASAR_MAX_CONCURRENT_TURNS here                   503 Retry-After
  │  the lease: UPDATE ... WHERE (free or expired) AND open RETURNING *   409
  │     (on PostgreSQL one statement alone, given back if refused: v85)
  │  budgets, on the row the lease returned: the conversation's, the day  429
  │  her turns' bucket, on her token: with the lease, or it given back    429
  ▼
Turn.arun ── txn: answer what a crash left unanswered; her message ───────▶ event turn.started
  │            (each txn in a worker thread; between them the turn holds none)
  │            (on PostgreSQL, the conversation as its last turn here left it,
  │             if the lease's counters say so: no reads, her message alone: v85)
  ├─▶ model call ··· awaited, outside any transaction, through the provider's gate:
  │     a slot (16 in flight) · retries with full jitter · circuit breaker
  │     (a turn asked for as a stream: the call asked to stream, each piece of
  │      its text as it comes ─────────────────────────────────────────▶ model.delta
  │      an attempt that fails after saying some ──────────────────────▶ model.retracted
  │      no row holds either: v87)
  │   txn: the ledger row (always) · counters + the lease renewed (one UPDATE)
  │        · the assistant message ──────────────────────────────────────▶ event model.call
  │        (on PostgreSQL one statement, no transaction of its own: v84)
  │
  ├─▶ each tool call: store.run_tool, ONE transaction
  │     (a call that only reads, on PostgreSQL: none — her slice kept, or read
  │      in one statement, and its record one statement, written only while
  │      her write_seq is the one it read, else run again: v85)
  │     (a call that writes, on PostgreSQL: none either — run on her slice as
  │      a read is, its ids drawn while her write_seq is the slice's, and its
  │      change with its record ONE statement: her row locked, written only if
  │      her write_seq and the lease are as the call found them, else run
  │      again; the slice it leaves kept; a customer whose writes keep losing
  │      sent below for a second: v86)
  │     lock the customer (FOR NO KEY UPDATE) · her slice, in order: the one kept
  │     from the last read if her write_seq has not moved · run the
  │     benchmark's tool on a copy · guards (money, isolation, values) · diff
  │     · SAVEPOINT: write_seq + 1 · UPDATE ... WHERE version = v · INSERT · outbox
  │     · the tool message and audit rows, the lease checked ───────────▶ event tool.result
  │       (the record one statement on PostgreSQL: v84)
  │     a version conflict: rolled back, run again on what is there now (3 tries)
  │     a rule the database enforces: undone to the savepoint, recorded as refused
  │       (on PostgreSQL the one statement refused runs here again, to be: v86)
  │     any other failure: answered as one the platform could not carry out
  │
  └─ until the agent replies — or a cap, a budget, the provider: a fallback reply
     txn: the lease checked and released, the fallback ─────────────────▶ event turn.completed
          (on PostgreSQL one statement, no transaction of its own: v84)

  any wait on the database: PASAR_DB_TIMEOUT (10 s) at most, then        503 Retry-After
  and while it has stopped answering, at once (v83)
```

Every step commits before the next begins, and each event a stream sends with
an id is the row that step wrote; the model's text as it is said (model.delta,
model.retracted: v87) has no id, and its step's model.call holds what was
kept. A heartbeat renews the turn's lease every third of it
while the turn runs, however long one model call takes, and every write the turn
makes checks that it still holds it: a turn that lost its lease writes nothing
more. A process that dies mid-turn leaves a conversation whose
last committed step is true; its lease expires (`PASAR_LEASE_SECONDS`), and the
next turn first answers any tool call left without a result —
`interrupted: this call was not run` — because a model API refuses a
conversation with an unanswered call, and because the call did not run: its
world change and its tool message commit together or not at all.

---

## The seven areas

### 1. System determinism

The same inputs give the same outputs, and the service can prove it after the
fact.

- **One clock.** The world's time is frozen at 11 November 2026, 10:00
  Singapore (the 11.11 sale), as the benchmark's; the prompt says so and the
  conversation records it (`provenance.world_clock`). The service's own times
  are UTC.
- **Ids as the benchmark makes them.** One sequence per tenant (on SQLite, a
  counter row), so a conversation on a fresh tenant names what it creates
  exactly as the benchmark's episode does (`RET0001`, `REF0002`); each call's
  ids are kept. A sequence gives its next value without holding anything to
  commit (v79): the counter row it replaced made every write of a tenant that
  created a row wait for every other (Measured, below). What a sequence gives
  is never taken back, so a call rolled back and run again leaves a gap, which
  replay does not mind: it gives each call the ids it was given.
- **Provenance.** A conversation records the model and its settings, digests of
  its system prompt, the policy and the tool schemas it was shown, the tools'
  checks version and the platform's money guard — fixed when it opens.
- **Replay** (`replay.py`, `python -m pasarbench.service replay <tenant>`,
  `GET /v1/admin/tenants/{id}/replay`). A tenant's starting world is a pure
  function of its name (`demo`, `task:<id>`, `synthetic:<n>`, digest checked).
  Every dispatched tool call is re-run against it, customer by customer, in the
  order of the states they read (`world_seq`: the writes committed to the
  customer before the call read); each must read the same state, give the same
  answer (`result_sha`) and make the same changes, and the rebuilt world must
  equal the database. The log and the world are read in one snapshot, so a
  tenant can be replayed while it takes traffic. A mismatch means the tools or
  the world builder changed (the digests say which), a row was edited outside
  the service, or a write ran without the lock.
- **The benchmark's order.** Every world row keeps its place (`pos`): the
  seed's order, then new rows in the order their customer's writes committed.
  A tool that lists rows lists them as the benchmark's dicts would — on
  PostgreSQL too, which moves an updated row and returns rows in no order
  unless asked.
- **Exactly-once effects.** An `Idempotency-Key` makes a retried request
  return the first one's answer, byte for byte, instead of running again (one
  customer message, one refund) — whatever that answer was, an error included,
  once the turn had begun, and the turn's own if its end was written and only
  the database's answer was lost (v84); a tool call's change and its record
  commit together.
- **The same model calls.** Real models run at temperature 0 with reasoning
  off where the provider has a switch (RUNBOOK 1s); `mock` and `scripted` are
  deterministic, which is what lets the parity test and the load test's replay
  be exact.

*Checked:* parity — 313/313 identical to the benchmark's episodes on both
databases; replay in the tests and after every load run (`identical` in the
table below); a tampered row found.

### 2. Performance and concurrency

- **No transaction spans a model call.** A model call takes seconds; a tool
  transaction takes milliseconds. Connections are pooled and held only for the
  latter.
- **A turn waiting on its model holds no thread** (v81). A turn is a coroutine:
  each of its transactions runs in a worker thread for the milliseconds it
  takes, and the seconds of a model call are awaited, so a process holds as
  many waiting turns as it admits, not as it has threads. An admitted turn's
  transactions have `PASAR_THREADS` threads of their own, apart from every
  other handler's, so a burst of new requests never queues in front of the
  turns already running, which hold leases and slots until they finish.
- **Locks where the invariants are.** A write locks its customer (one row,
  `SELECT ... FOR NO KEY UPDATE` — which every writer of hers waits for, and
  her foreign keys' checks do not: with `FOR UPDATE`, opening a conversation
  of hers while she wrote could deadlock, v86), so two conversations of one
  customer write one at a time and two customers never wait for each other.
  On PostgreSQL, since v86, the lock is taken by the one statement that
  writes the call, as it begins, and that statement writes only if her
  write_seq is still the one the call ran on: a write that ran on her world
  before another's committed writes nothing and runs again. Versioned rows
  (`UPDATE ... WHERE version = v`) catch a read-modify-write gone stale; the
  lock is what stops two inserts that each read the same total (two refunds).
  The tests race both on PostgreSQL: without the lock the version check still
  turns a stale cancellation into a retry that keeps both changes, and two
  refunds both pass. Since v79 that holds for a new row's id too: it comes
  from the tenant's sequence, taken without a lock, where the counter row it
  replaced was one lock all of a tenant's creating writes shared (Measured;
  `test_ids` holds one customer's write open and times another's).
- **Reads take no lock** and see one snapshot (REPEATABLE READ) — on
  PostgreSQL, since v85, one statement and no transaction: the customer's
  slice as kept, or read in one statement, and the call recorded by a
  statement that writes only while her write_seq is still the one the slice
  was read at; else the call runs again on her world as it is now.
- **Backpressure, not queues.** Per process: at most `PASAR_MAX_CONCURRENT_TURNS`
  turns (else 503 at once, Retry-After). Per provider, at most
  `PASAR_PROVIDER_CONCURRENCY` calls in flight — the deployment's, each process
  taking its share (v82) — and a turn waits up to 30 s for a slot, then ends
  with a fallback reply, `provider_unavailable`. Per tenant, a bucket every
  process shares (429); per customer, on her own token, a bucket of her
  requests and one of her turns, and the tenant's bucket keeps a quarter of
  its burst for its key (v90). A provider that fails five times in a row is not
  called for 30 s, from any process (circuit breaker); transient errors are
  retried with full jitter, three tries, and no call is sent while its
  provider's breaker is open.
- **One turn at a time per conversation**, across processes: a lease row with
  an expiry (60 s), taken with the row it protects (`UPDATE ... RETURNING`),
  renewed by a heartbeat every 20 s while the turn runs and checked by every
  write the turn makes; a dead process frees its conversation within a minute.
- **Every wait on the database ends** (v83). On PostgreSQL, `PASAR_DB_TIMEOUT`
  (10 s) bounds them all: a statement the server ends at 80% of it, a
  connection lent from the pool is back within it or a watchdog shuts its
  socket, a new one is made within 5 s, and the kernel gives up on a peer
  gone silent. Once the database has been seen not to answer, a checkout is
  refused at once — but for one at a time, a second apart, that tries it —
  until a connection answers again, so an outage holds no thread and no
  connection a request (Measured).
- **Fewer round trips, and less CPU in each.** The catalog (products, sellers,
  livestream claims) is read-only to the tools and cached per process; a
  customer's slice is kept by the write it was read at, so a tool call whose
  customer's world has not changed since reads one row instead of twelve
  tables; the step's counters and the lease renewal are one statement; every
  statement is built once; a pooled connection is checked by its socket rather
  than a round trip. A turn of this workload is 42.8 statements in 8.3
  transactions (68.8 before v80, a ping before each transaction included). And
  on PostgreSQL, since v84, a step's writes are one statement — a model call's
  ledger row, the conversation's counters and lease, the message and its
  event; a tool call's record; a turn's start and its end — and those that
  stand alone run without a transaction of their own: a turn is 30.8 round
  trips where it was 60.7, counted by PostgreSQL (Measured). And since v85 a
  turn reads nothing it already has: a customer's slice is one statement
  where it was eleven, a call that only reads is its record alone, and the
  turn's start is the lease and her message, the conversation kept from its
  last turn on the process while its counters say no one has written to it
  since — 14.6 round trips a turn, in 0.6 transactions (Measured). And since
  v86 a call that writes is two statements and no transaction — its id, and
  its change with its record — and the slice it leaves is kept: 10.7 round
  trips a turn, in 0.2 transactions, none of them a tool call's (Measured).

*Measured* — below.

### 3. Core data and storage

- **Schema** (`schema.py`): every world table keyed by tenant first
  (`PRIMARY KEY (tenant_id, order_id)`), so two tenants can share order ids and
  never see each other's; foreign keys, CHECK constraints (statuses, amounts,
  non-negative credit), an index for every way a tool reads (`orders` by
  customer, an order's children by order); JSONB on PostgreSQL. Money is
  integer minor units, as in the benchmark.
- **Authorization in the data layer.** A tool call sees one customer's slice:
  another customer's order does not exist for it, whatever the model asks. A
  new row may name only the customer's own orders (the isolation guard). Store
  credit is given in the customer's account currency (P5.3), and what goes
  back for an order — its refunds and the credit naming it, in any currency,
  counted exactly in SGD at the platform's rates — never passes what was paid
  (the money guard); credit naming no order is the policy's to bound, not the
  platform's. A new
  row's amount is a positive whole number a column can hold (the value guard),
  and a write the database refuses anyway is undone to a savepoint and recorded
  as refused, by the rule it broke — on PostgreSQL, since v86, the one statement
  that would have written it is refused whole, and the call runs again in a
  transaction to be recorded so: the savepoint is the rare path. A refused call
  is logged as the tools log their own refusals.
- **Statistics for a new tenant.** Seeding a tenant ends with ANALYZE of the
  tables it filled (PostgreSQL, v85): until autovacuum's next one, the
  planner's statistics would not count it, and a customer's slice was planned
  as a scan of her tenant (WHAT_FAILED #74).
- **Migrations** (Alembic, `pasarbench/service/migrations`): the tests migrate
  an empty database to head and compare it with `schema.py` — no difference on
  either database — then down to nothing and up again.
- **Audit, outbox, ledger.** `tool_calls` and `actions` (the benchmark's action
  log, line for line) record every call; `events` every step; `outbox` gets an
  `escalation.created` ticket in the same transaction as the escalation —
  delivered by each process's relay to its tenant's helpdesk, signed and
  tried again (v93, `relay.py`), or, for a tenant with none, read by a
  poller of the operator's (`GET /v1/admin/outbox`) and acknowledged;
  `usage_ledger` one row per model call, summed by tenant, UTC day and
  model into `spend_days` by a trigger as it is written (v94).
- **Retention and erasure** (v89, `erasure.py`): a conversation's text — its
  messages, events, tool calls' arguments and errors, the answers kept for
  retries — is erased when its storefront asks, or once its tenant's period
  has passed since its last turn or its closing; its ids, counts, cost and
  outcomes stay, and so does the ledger ([below](#retention-and-erasure-v89)).
  A customer's erasure takes her world's words too — her name, email and
  phone, her addresses and card digits, the reasons tools wrote — replaced,
  not deleted, and keeps her world as it was left for replay to start her
  from ([below](#erasing-a-customers-world-v91)).
- **SQLite** for one machine and the tests (WAL, foreign keys on, a write
  transaction takes the database's write lock at BEGIN); **PostgreSQL** for
  anything with more than one process.

### 4. Interfaces and protocols

- **REST under `/v1`**, an OpenAPI document generated from typed request and
  response models (`/docs`, `/openapi.json`); the tests pin the exact route
  list.
- **Server-Sent Events** (`?stream=true` or `Accept: text/event-stream`): each
  committed step as it happens, each with its event id. The turn is a task of
  its own, started before the response is, so a client that drops the stream —
  or is gone before it starts — loses nothing: the turn runs to its end (a
  server stopping waits for it), and `GET .../events?after=<id>` returns every
  event since. Between them, the model's text as it says it (v87):
  `model.delta {step, attempt, text}` frames, at most one every 50 ms after an
  attempt's first, and `model.retracted {step, attempt, chars}` when an
  attempt that said some fails before the gate tries again — frames no row
  holds, so with no id: a client keeps a step's text from the attempt its
  `model.call` ends, and what a client that dropped the stream missed of it
  is that `model.call`.
- **Errors are RFC 9457 problem details** (`application/problem+json`), each
  kind its own `type` — `turn-in-progress`, `budget-exhausted`,
  `idempotency-key-reused`, `database-unavailable`, ... — so a client branches
  on the type, never the wording; 429 and 503 carry `Retry-After` wherever
  waiting helps (not a conversation that has spent its budget: it needs a new
  one), and a rate's 429 says whose limit it is, `"scope": "customer"` or
  `"tenant"` (v90).
- **Idempotency-Key** on the two POSTs that create things; replayed answers
  carry `Idempotent-Replayed: true` and the first answer's bytes (kept as text:
  JSONB would reorder their keys), a retried stream its last event. Freed only
  for a request turned away before it wrote anything; a running request's key
  lives as long as its turn (the lease's heartbeat), one whose request died
  with its process expires with the lease, and one whose request the database
  did not answer is forgotten once it answers (v83) — or, if the turn had
  finished and only its answer was lost, keeps the turn's answer (v84). The
  same key with another body: 422; while the first is still running: 409.
- **Input with the shape it should have.** Every id in a path or query must look
  like one, and no field may carry a NUL character, which PostgreSQL's text
  cannot hold (422); a NUL the model sends is stored as U+FFFD.
- **Auth:** a tenant's `Bearer` key, stored as SHA-256, revocable (effective
  within 30 s everywhere); a customer's own token, which her storefront signs
  and which reaches her conversations alone (v88,
  [below](#a-customers-own-token-v88)); the operator's token for `/v1/admin`,
  off unless set. Another tenant's conversation answers 404, not 403 — and to
  a customer's token, another customer's does. A browser on another origin
  reads the answers only of the origins `PASAR_CORS_ORIGINS` names.
- **Pagination by key**, not offset (`before=<id>`); `X-Request-ID` on every
  response.
- **Operations:** `/healthz` (the process), `/readyz` (the database answers
  within 2 s, whatever it does, and has the schema), `/metrics` (Prometheus:
  requests by route template, turns by how they stopped, model calls, tokens
  and cost, tool calls, conflicts, rejections, calls in flight per provider,
  requests the database did not answer and why, whether it has stopped
  answering — never an id in a label). Logs are
  one JSON object a line, with ids, counts and timings, never what anyone said —
  by construction: an exception is logged as its type, SQLSTATE and frames, not
  its message (a database's can quote the row it refused), the engines keep
  bound values out of their errors, and uvicorn's loggers share the formatter.
  `/v1/admin/profile` samples where the process's CPU goes, every thread, and
  `/v1/admin/nodes` lists the processes that share the deployment's limits
  (Operating it).
- **Keys go to their provider and stop there.** Each from its provider's own
  variables, to that provider's endpoint; a redirect is refused, not followed
  (urllib would follow it, `Authorization` and all, to any host).

### 5. Testing and quality assurance

`tests/test_service.py`, in the repo's own style, run by `run_tests.sh` when
the service's dependencies are installed and by its own CI job against a real
PostgreSQL (`.github/workflows/tests.yml`), which also builds the image and
runs it:

| what | how |
|---|---|
| parity with the benchmark | all 313 reference solutions through the HTTP API; verdict, final world and action log against the benchmark's own episode, and the system prompt the model is shown, byte for byte; on SQLite and PostgreSQL |
| the benchmark's episodes through the API | the episode driver behind `scripts/service_sweep.py`: each traced step for step as the benchmark traces the same episode (calls, arguments, the answers' digests, replies, context length), re-scored to the same verdict; the whole kit on a stand-in provider with no key (`--self-test`, in CI): the model's real HTTP path, the customer's, the ledger, replay, and no key in the server's process |
| replay | a quarter of those tenants replayed; a tampered row found; every load run replayed |
| concurrency | eight refunds raced; the lock removed and the double refund shown; a stale cancellation retried by the version check; one customer's write held open while another's takes a new id without waiting (10 s with v78's counter row), and sixteen at once each get their own, none lost or repeated (PostgreSQL) |
| isolation | another customer's order invisible, a credit naming it refused, two tenants' rows apart |
| protocol | idempotency (replay, mismatch, in progress), the lease (409), admission (503), rate limit (429), SSE order and recovery, problem details, auth and revocation, pagination |
| failure | a provider down: retries, fallback reply, breaker open, nothing charged; a crash mid-turn: the lease holds, then the unanswered call is answered; a lease lost mid-turn: nothing more written, the answer kept under the key; a lease taken while a tool call runs, the call's record running into the new holder's rows: 409, kept, and no answer of its own written to the call; a turn whose end was written and whose answer the database lost: 503, then the turn's answer under its key, the retry replayed and nothing run again — on both databases |
| a model's arguments | 1e400, a voucher of 0, a credit of 10**19, a 300-character tool name, credit not in the account's currency, credit against an order in another currency counted in SGD, an empty order id, NUL characters from the customer and the model — each answered, the turn replying, on both databases |
| long turns | a model call twice the lease: the heartbeat keeps the lease and the key, a retry and another message are both turned away, and the retry then gets the answer (the test fails with the heartbeat off); a stream on a server that ran no startup |
| order and logs | a customer's rows in the benchmark's order after updates, on both databases; an exception logged without its message |
| money | prices exact to the microdollar, costs additive, effective dates, budgets for a conversation and a tenant's day |
| a customer's slice, kept | a second read with her write_seq unchanged uses the first's slice (one read of her tables, the same answer); a write makes the next read read again, and it sees the write; rows keyed by plain str; `copy_world` equal to `deepcopy`, a nested value included, and nothing the copy changes reaching the original; off at 0; on both databases |
| the pool | a connection back within seconds is lent with no round trip, one idle longer is pinged, and one whose session the server ended (`pg_terminate_backend`) is replaced either way before it is lent: the next transaction runs, on a new session (PostgreSQL) |
| a database that goes silent | a connection's bounds as the server holds them (`statement_timeout` at 80% of `PASAR_DB_TIMEOUT`, idle in a transaction at three times it) and as the kernel does (keepalives, `TCP_USER_TIMEOUT`); a statement past it ended by the server, the connection kept; one held on a lock past its deadline shut down by the watchdog, the next checkout refused at once, one a second later answered and the silence over; a shorter deadline's shutdown refusing nothing, and a longer one held to the timeout; after a restart, the first trial replacing a dead connection within its own checkout and ending the silence at once; an operator's long work not bounded; a listener that never answers: a connection given up in 2 s, then `/readyz` and a request answered 503 at once; `/readyz` within 2 s where connecting takes 5, and 200 at once with every connection of the pool lent; a turn's write held past the timeout answered 503, its lease given back by the releaser within 2 s or by the conversation's next turn at once, and its Idempotency-Key forgotten so that the same request runs again under it (PostgreSQL); the rules for a trial — one at a time, the next after one fails, even as it makes its connection again, or is never heard from — and a silence said once a minute at most; what is not the database failing to answer — a serialization failure, a deadlock, a statement's own limits, a constraint broken, a table SQLite does not have, a FATAL refusing a connection; a write that waits out SQLite's lock answered 503 and its key forgotten; a lease whose transaction went unanswered owed back; a database without the schema 500 |
| one statement a step | each one-statement write compiled again with its own parameters as SQLAlchemy's column keys, nothing added to it; the same two turns — three tool calls, an escalation among them — and a turn its provider fails write the same rows one statement a step as one at a time, in 37 statements and 10 transactions fewer (v85: the reads and the turn's start too; v86: the write, two statements and no transaction where it was twelve in one); a turn whose lease is another's writes its model call's ledger row and nothing else — its end, a tool call's record and its start not so much as an event id drawn — and a read recorded alone writes nothing either, saying whether the lease or her world moved; a statement that stands alone timed from when it has its connection, not from before a wait for one; a turn that loses its lease mid-way answers as on SQLite, its key kept (PostgreSQL) |
| what a turn keeps (v85) | a conversation's turns on one process read nothing back — the first from what its opening wrote, the next from what the turn before left: 8 statements and no transaction for two reads; after another process's turn, the next turn here reads the conversation whole again; a read on a slice kept from before another process cancelled her order runs again on her world, recorded at the write after, and answers that the order is cancelled; a turn that may not run never takes the lease — eight requests at once from two processes on a conversation out of turns are each told 409, out of budget 429, none that a turn is running; a slice in one statement equal to the slice one table at a time — row order and value types too — for every customer of two worlds; a tenant seeded a moment ago in the planner's statistics, and a slice of it reading a bounded number of buffers an order (33 for one order, where the first statement read 1.1 million); the conversations kept within their budget, counted as Python holds them, their tool calls' arguments too. Throughout the suite, every slice and conversation used from what was kept is compared with the database as it is (`store.CHECK_KEPT`) — the 313 reference solutions and 40 multi-turn episodes on both databases among them — a difference fails its turn, and the suite fails if any was found (PostgreSQL) |
| one statement a write (v86) | the statement whose lease is another's, or whose customer's world has moved, writes nothing — not her row, not the rows it changes or makes, not the ticket or the record, nor draws an event id — and says which; once both are as the call found them it writes all of it; a row of hers, or her own row, changed behind her write_seq ends it in its guard's error, nothing written; a value past its column refused, not cut; a write of hers in progress — the statement or the transaction — does not hold up opening a conversation of hers; a statement that waits for her lock, held by a write that then commits, writes nothing (no second 60% refund); two 60% refunds on two processes, the first written after the second: run again, and refused; eight 30% refunds at once on two processes: three paid, her writes numbered 1, 2, 3; a write on a slice kept from before another process's write draws no id on it and takes the next, in one statement; a deadlock (40P01) run again with the id it drew; a lease taken mid-call: 409 at once, one statement, one id; a write that loses on her world read anew sends her writes to the transaction for the while, then one statement again; the slice a write leaves kept — her world read once for a cancellation, a read, credit and a read; a change the store refuses recorded once, as refused, in a transaction, with the id the statement drew; the platform's own refusal sends no write; the database failing under a tool's own statement — its id, a catalog row — fails the call with no SQL shown to the model, 503 once it has stopped answering; the statement's UPDATEs key lookups, as sent and as cached (the generic plan), on a tenant among others; with `PASAR_SLICE_CACHE=0`, a row another system changes between the read and the write caught by the guard, and the call run again; a change to a table, a field or a key the statement does not write given to the transaction. Each check was shown to fail with the defect it guards against put back: 20 mutants, 20 caught (PostgreSQL) |
| turns that wait | 24 turns at once on 4 worker threads, three model calls of 0.5 s each, done together in 1.7 s, not the 9 they would take a thread each; a running turn finishes in 0.6 s while every other handler's thread is held for three; a turn cancelled while it waits for a thread gives its slot back; the gate's slots shared by threads and coroutines, its retries the same from either |
| limits a deployment shares | 16 calls at once shared out 6, 5 and 5, and given back by a process that leaves at once and by one that dies within three heartbeats; a limit resized under waiting threads and coroutines, and shrunk below the slots in use; a tenant's bucket for two processes refusing the 4th request where each process's own admitted 6, remembering a refusal until the time it gave, draining a bucket spent under a slower rate at the new one, two processes with different rates on one bucket admitting no more than the looser allows, 24 clients on 4 processes at 3,000 a second admitting no more than the limit, a full bucket whose time is ahead saying how far, and on a database not migrated counting alone, as v81 did; a stop held on a heartbeat that never ends going within its timeout, and no row written after it; a breaker opening in one process held open in the other and adopted once; a call not sent, nor sent again, once its provider's breaker is open, and not counted the provider's failure; two servers on one database refusing a tenant's 3rd request whichever it reaches; `auto` sharing on PostgreSQL, and on SQLite for `serve --workers 2`; a malformed `PASAR_WORKERS` stopping `serve` alone; on PostgreSQL, with heartbeats 30 s apart, a join, a leave and an opening heard at once, a listener whose session is ended listening again with nothing logged outside the service's lines, and the tables UNLOGGED — on both databases |
| tokens streamed (v87) | a streamed answer put back together is what the backend's `parse()` reads of the whole one, for chat completions and Anthropic's messages, the shapes providers send among them (tool calls with no index or two under one, names repeated or split, usage in the choice or null, reasoning and thinking left out); the stream read as Server-Sent Events are at every size of piece from one byte to all of it (CR, LF, CRLF and no other line end — U+2028 raw ends none —, a byte order mark, blank data, a byte not UTF-8); an error in a stream the refusal the same error is as a status, retried alike; a stream that ends before its answer says why it stopped (`[DONE]` or not, mid-event or not) a dropped connection, retried, and one dropped after its answer whole kept; a provider that answers whole read as whole; an astral character sent as two escaped halves said and kept as one; through the service: the first text read while the provider still held the rest, no id on a delta, the pieces together the step's `model.call` and the reply, a failed attempt withdrawn before the next — every character it sent first —, frames run together at most every interval and each attempt's first at once, a cancelled or failed turn's waiting text sent before its end, U+2028 escaped in every frame, nothing of it logged, a model that does not stream and a call never made said to be neither, `first_token_ms` and its histogram; the provider's connection kept across an error in its stream; the load test's reader; on both databases. Each fix's defect was put back and its check failed: 16 mutants, 16 caught |
| a customer's own token (v88) | a token as a storefront's JWT library signs it taken, and 50 that are not each refused saying why — a signature cut short or of another tenant's key, `alg` none or HS512, `crit`, a kid that is not a string, a part spelled two ways, NaN, times before the epoch or past any, a lifetime past `PASAR_TOKEN_MAX_SECONDS` (at its default and at 600), half a surrogate pair, 4097 characters, each bound at its edge; a revoked key refused once its 30 s are out, a rotated secret, a row moved to another tenant or given another salt; the key derived as it always was (a known answer); her conversations alone — another customer's 404 read, posted to, streamed, closed, listed or paged past, no lease taken or event written —, opened for her on the model and market signed for; the ledger, the audit log and the system prompt 403; a failed provider's words and her model's `base_url` not shown her — in the answer, the stream, the events, the replay under her key, and the answer kept once the database lost it; her Idempotency-Keys apart from another customer's and the storefront's, the storefront's as v87's; her token held to the tenant's rate; only the operator makes or revokes a key; a database that does not answer a 503, not a refused token; one not migrated to 0004 refusing tokens and serving keys, asked once in 30 s; 0004 run again after it was cut off, and over an invalid index; her list by its index on a tenant among others (EXPLAIN); a turn on her token as many statements as on the key; the CLI, which takes no key as an argument; CORS from the origins named alone; the load test's `--customer-tokens`; on both databases. Each check was shown to fail with its defect put back: of 177 mutants, 42 passed the first checks; 35 are caught now, six no check can tell from the code as it is, and one (a warning every 30 s, not every minute) only a clock of the test's own could |
| retention and erasure (v89) | a conversation erased by the storefront's key — her token 403, another tenant's 404 — and every one of a customer's, all or none (409 while a turn holds one; 66,000 of them in one transaction, past PostgreSQL's 65,535 parameters a statement); what she said in none of its rows — messages, events, tool calls' and actions' arguments, errors and ids, a tool's name the model made up, the answers kept under its keys — nor in SQLite's file; the ledger, the opening's key and the world's rows kept; a turn whose lease expired, erased under it, writing nothing after, nor its key's answer, nor an answer owed while the database did not answer; an answer kept as the erasure runs waiting for it (PostgreSQL) and keeping nothing; a reader past every event told, on SQLite too; a conversation closed as it is erased closed once; the history cache keeping out what its process erased; replay leaving out a customer with an erased write and running the rest; a period set by the API, the tenant's creation and the CLI, within its bounds; a sweep a batch at a time from where the last ended, past a conversation a turn holds, checking its last turn again, run again on a deadlock, counted as each batch commits; the sweeper's first sweep within a minute, and its failures counted and survived; its plans by index on a tenant among others, custom and generic, the tenant's erased years left behind (20 rows in 4 buffers of 20,000) and a tenant with none past its period read in 2; 0005 run again after it was cut off, tagging the answers kept before it in a statement of its own, its indexes partial and built CONCURRENTLY; the settings and the CLI; on both databases. Of 103 mutants of the new code, 38 passed the first checks: 26 have a check now, one would need an erasure held between two statements, the rest make no difference a check can see; of 34 mutants of the reviews' fixes, 30 failed a check, three make no difference, one has a check now |
| a customer's own limits (v90) | her bucket's names apart — by kind, tenant and customer, a digest past 128 characters of the pair and the boundary between them, every pair of ids of up to 64 characters within 128 —; the settings' bounds (NaN, infinity, a burst not refilled within an hour, more turns at once than an hour's) and their variables; on both databases and both kinds of limit, her bucket taken before the tenant's — her 3rd request refused for her (`scope: customer`), told her rate's wait, taking nothing of the tenant's — and refilled as far as its time moved back, a time ahead waited out; the tenant's bucket keeping a quarter of its burst for its key — customers' tokens 6 of 8, the key the other 2, a token told the storefront's wait and not its rate, the key's refusal remembered told to a token with its reserve's refill (3,000 s, not 1,000) — and a burst of 0 refusing tokens too; her turns, 2 at once, the 3rd 429 told a minute, its lease given back and the key's turn run in it at once, asked again refused with no statement, streamed refused before its stream; a turn on a closed conversation or whose model was withdrawn not counted — given back with the lease on PostgreSQL, one turn and not two —; another customer's turns her own, the key's held to none; her rate or turns at 0, none; on PostgreSQL her turn in her lease's statement, a token's turn as many statements as the key's, two servers sharing her buckets, the read of her wait failing (429, the lease given back, counted), `rate_limits` renamed away (her turns served, counted in the process), a lease statement past its timeout not run again without her bucket; the heartbeat forgetting her buckets an hour unwritten and no sooner; a process's buckets forgotten once refilled, looked over once each time they double. Of 114 mutants of the new code, 40 passed the first checks: 37 are caught now, three make no difference a check could see; each fix's defect put back fails its check |
| erasing a customer's world (v91) | her world's words replaced and nothing of another's — her name, email, phone and the digits she verifies with, her addresses and card digits, the reasons of her refunds, returns, escalations, seller messages, credit grants and vouchers, a ticket's quoted reason (one a v90 process wrote, naming no one, found by its payload), each tool call's digest (and, by 0006, those erased before it) —; the tools on her erased world (her profile answers `erased`, no answer verifies her); no conversation opened for her after (409), one opening as she is erased closed with the rest, a write of hers in progress holding up neither; batches of at most `CHUNK` conversations and `ROWS` rows, one a sweep holds waited for, a 503 between closing and batches showing nothing and finished by the next erasure, a conversation's or a sweep; her world erased again after a write of hers; replay starting her from her snapshot and running and comparing a write after it, the snapshot never moved back; each conversation counted once; 0006 cut off and run again; 66,000 conversations as the API erases her, 1,000 a batch, each taken by its primary key as sent and as a cached plan has it |
| a body bounded before it is read (v92) | the API's longest message — 8,000 emoji as `json.dumps` writes them, 96,015 bytes — taken, and a byte past the cap refused 413; a body of exactly the cap taken, a cap of 0 taking any; a body past it by its Content-Length refused with none read, and chunked refused as it crosses it, and counted; the caller checked from the headers first — no key, a wrong one, the admin API off —, `Bearer` and two spaces the key; a key revoked after the process served it refused once its cache's 30 s are out; the guard's 503 when the database does not answer; read coalescing's first text at once, then at most once an interval. Of the mutation review's mutants of v92's guard, five passed the first checks; each has a check now |
| an outbox relay (v93) | a ticket delivered to its tenant's helpdesk — POSTed once, to its URL, its event id and attempt, signed (the signature verified over the body as sent; a known answer; five minutes either side and not a second past) — and not listed for a poller; a 5xx tried again at its wait, the helpdesk then waiting too (its failures in a row, 10 s doubled each, and a Retry-After), the rest of its batch put back untried, its next tickets passed over meanwhile and the waits growing; given up on after its attempts, listed, and sent again when the operator asks (one not given up on left as it was); a timeout, a hang, a slow drip, a redirect and a refused connection each named, a 2xx with a slow body delivered; a `Retry-After` of `²`, `①`, Arabic-Indic digits or an overflowing date ignored and the batch's other tenant delivered; three tenants due: ten a claim, five of a tenant, the next claim from the tenant after the last; a claim passing over another's at once (SKIP LOCKED); a lease ended and claimed again: the first's send finds it another's; a lease nearly spent: no send begun; a statement failing mid-batch, a relay stopped, a put-back that deadlocks: the rest put back untried; a ticket acknowledged as it is sent counted gone; her erasure rewriting her tickets in id order and writing a notice naming hers — due a minute after the lease of one being sent, in every chunk, a second erasure's not naming the first's — and a ticket claimed before it sent erased; a helpdesk's URL https or loopback, a port to 65535, never quoted when refused, shown as its origin; sixteen setting one helpdesk at once; its counts and listings; the settings' bounds and the secret not shown; 0007 as `schema.py` has it, predicates and default, run again; the plan of a claim among other tenants; the relay thread stopped with its process; the CLI; on both databases. Of 156 mutants, 60 passed the first checks: 51 have a check now, nine make no difference a check could see; of 21 mutants of the reviews' fixes, two passed and have a check now |
| the ledger summed by day (v94) | each call's ledger row summed into `spend_days` as it is written, its sums by tenant, UTC day and model the ledger's own; rows written by plain SQL (a process of v93's) summed too — one of a day before (23:59:59 UTC that day's), one of another model —; what a tenant spent today the sum of its ledger's of today; the usage report by model and by day the ledger's sums, `since` and `until` by whole days; a daily budget read from it on both paths — the turn that passes it stopping there, the next 429 —; on PostgreSQL a turn with a budget in the statements of one without; 0008 down and up again on a ledger already written, the rows written meanwhile summed, its trigger `schema.py`'s word for word; eight writers of 25 rows a transaction at once, none deadlocked, none lost; a row written in a session fourteen hours ahead of UTC summed on its UTC day; the day's spend read by `spend_days`' key among 2,000 tenants of 30 days, custom plan and generic; a turn that passes a budget at 23:59:50 UTC stopped, one whose next step comes at 00:00:05 running it; 0008 on SQLite summing the ledger before it makes the trigger, inside the sum's transaction; a process on a database at 0007 not ready (`/readyz` 503); on both databases |
| a relay that sends at once (v94) | three tenants' fifteen tickets to helpdesks that answer after 0.4 s sent at once, in under 1.2 s; a helpdesk that has failed sent its first ticket alone and the other four at once after it, its failures cleared — and, the first failing, the other four put back untried, due when it is next tried; two of five failing at once: three delivered, two tried again, the helpdesk paused once, for the longest Retry-After; a helpdesk that hangs past the bound holding no other tenant up (theirs delivered within 0.5 s); eleven tenants due: a claim of 50, five each, the next from the eleventh; a statement failing in one tenant's stage — what it was to write left to its lease, the rest of that tenant's put back untried, the other tenant's sends going on to their end, then raised; a lease of four bounds that runs out between a tenant's stages: the second not begun; a failed helpdesk's first ticket acknowledged after the claim: the next sent alone, and, failing, the rest put back; one tenant's statement held 1.5 s past the 1 s bound: another tenant's send, answered meanwhile, delivered and its helpdesk not paused; a read that waited until less than two bounds were left: nothing sent, put back; nine helpdesks whose names' lookups hang beside one that answers, a claim's worth at once: that one's tickets delivered |
| v94's mutants | a check for each of the 35 mutants of v94's new code the suite let pass (of 146): the lease four bounds, as a claim sends and as another claims; a ticket failing while another relay holds it, or while the operator acknowledges it, counted gone and the other's lease kept; the longest Retry-After; the delivery time and the delay metric when the helpdesk answered; a send within its bound; no unpause for a helpdesk that has not failed; one event loop for a relay's life, a connection kept between claims; two sessions on their own shards, neither waiting; schema.py summing a ledger already written — cached tokens, UTC days through a session in Kiritimati — once; 0008 over a spend_days already there, analyzed; today's spend UTC's whatever the process's zone, and a row dated ahead counted as v93 counted it; a daily budget at its edges — spent equal to it, a call reaching it exactly, a second call 1.5 away, yesterday's and another tenant's spend not counted —; a tenant with no budget reading no spend; STEP_SPENT's parameter names checked; on both databases |
| a conversation's prefix for its provider's cache (v95) | on chat completions, Anthropic's messages and OpenAI's Responses, through a provider on the wire: four turns of nine requests — two steps a turn, calls whose arguments JSONB reorders (`cancel_order`, `escalate_to_human`, `list_user_orders`), a streamed turn, the history this process kept forgotten and read back, the last turn in another process — each request beginning, byte for byte, with the one before it, its tools and system prompt the same; a call's arguments sent back as the database keeps them (JSONB's order on PostgreSQL, the model's on SQLite); xAI's routing id the same in every request; on the messages API the system prompt and the last block marked, two marks a request, every message's content as blocks, the streamed requests marked as the others, the ledger's prompt the provider's three parts with the read cached, and the conversation recording that its model marks; nothing marked on the other two; the models file marking Anthropic's own API by default, a gateway when told to, no other API, and refusing `cache_marks` that is not a boolean or not for the messages API; `marked()` leaving the backend's request as it was; on both databases |
| a policy mode per tenant (v95) | a tenant's own mode, none: the deployment's, shown with the one in effect; set to jit, preload-named and back to null, each conversation opened after it given that mode's prompt, its digest recorded, one opened before keeping its own and running; another tenant's unchanged; a mode not one of the three, or none, 422 — on the tenant's PUT and on the operator's creation, which takes one; a customer's token 403 reading or setting it; the CLI showing, setting and setting back, exit 2 for no tenant or a mode not one of the three; 0009 down — a process at 0008 not ready, saying to migrate — and up, every tenant's mode null; on both databases |
| v95's mutants | a check for each of the 26 mutants of v95's new code the suite let pass (of 145): a deployment in jit — a tenant with no mode of its own shown it and opened in it —, a tenant set to preload in it, another tenant's PUT answered its own; the CLI's `policy` for no tenant, a mode shown and not set back, `create-tenant` with and without `--policy-mode`, and with a mode not one of the three (no tenant made); a messages-API model not told to mark sending no mark; a step of two calls sent on with both, in order, the last result marked; every text marked the backend's own; the models file's default read from the URL's host exactly (a port, a longer host, a path, a suffix, Anthropic's chat API); `cache_marks` a boolean, on the messages API alone; `PASAR_POLICY_MODE`'s three modes and no other; on both databases |
| a model call's transport | the same request through urllib and httpx side by side — the body byte for byte, the key, the content type, the user agent — the same answer, three calls over one connection kept alive; the same failures (a 503 and a 400 word for word, retried and not; a timeout, a refused connection); a redirect followed nowhere, the key never reaching the host it names |
| the profiler | against threads whose CPU is known: a long call charged 0.392 s of its 0.400, short bursts between waits 0.165 of 0.166, a thread waiting throughout nothing, and the stacks' sum the process's CPU; the endpoint is the operator's, runs one at a time (409), ends on DELETE; the CLI's summary and folded stacks |
| schema | migration to head equals `schema.py`, 0003's shared tables included; down and up again; 0002 on a database that has tenants: each gets its sequence after its counter, and down again the counter takes the last value back |
| the API's shape | the route list pinned; every `/v1` operation documents its problem responses |
| the image | on every push, run as a user runs it (`scripts/smoke_image.sh`): its CLI migrates and makes a tenant; its HEALTHCHECK says healthy; it runs as a user other than root and holds no `.env`; over real HTTP a turn, the turn retried under its key (the same bytes, no second turn), a stream, the audit log (`scripts/smoke_api.py`); every call replayed; stopped by SIGTERM. Published only after it passes |

`scripts/load_test.py` measures a real server (uvicorn in its own process,
real HTTP) — its throughput, its latencies and the CPU a turn costs it — and
replays what it made; `scripts/limits_check.py` measures two of them on one
database, against a stand-in provider that counts what it is sent (v82). `scripts/smoke_api.py` checks any running
server, a deployed one included, on a tenant made for it.

### 6. Cost accounting

- **Exact.** Prices are kept as integer microdollars per million tokens —
  every listed price is a whole number of them, MiMo's cached $0.003625 among
  them — so a call's cost is integer picodollars:
  `(prompt − cached) × input + cached × cached_price + completion × output`.
  No float anywhere; a month of calls sums the same in any order (tested).
- **A price book with dates** (`price_book`): a provider changes a price, a row
  is added, and each ledger row keeps the `price_id` it was charged at. A model
  without a price is never offered: a conversation does not open on it.
- **A ledger row per model call** — tokens (and whether the service estimated
  them: the mock, or a provider that sent no usage, which is estimated and
  charged, never free), cost, latency, the model the provider says it served.
  Charged even when the turn then fails. Of its prompt tokens, those its
  provider wrote to its cache (Anthropic says how many) are kept apart and
  charged at the price's write rate, where the book has one (v95).
- **Budgets:** per conversation (`PASAR_CONVERSATION_BUDGET_USD`, $0.50) and
  per tenant per UTC day (`daily_budget_usd`); checked before each call, so a
  budget is overshot by at most the calls already in flight, and what overshoots
  is recorded. A tenant's day is read from `spend_days` — the ledger summed by
  tenant, UTC day and model by a trigger as each row is written (v94) — and on
  PostgreSQL from what the turn's lease and each step's statement said of it.
- **Reports:** `GET /v1/usage?group_by=model|day|conversation` (by model and
  by day from `spend_days`, by conversation from the ledger), the CLI's
  `usage`, and Prometheus counters.

**Unit economics.** RUNBOOK 1s measured what a conversation sends: an agent's
225 conversations, about 7.8M prompt tokens in 1,600 requests and 0.13M out —
per conversation 34,667 prompt tokens in 7.1 requests and 578 out, 97.6% of the
prompt tokens from DeepSeek's cache. At list prices (OpenCode Go's per-token
metering for its models), with nine in ten prompt tokens cached, by the
service's own cost function:

| model | a conversation | 1,000 conversations | none cached | its hard cases passed (RESULTS §8) |
|---|---|---|---|---|
| `mimo-v2.6-flash`, thinking off | $0.00074 | $0.74 | $0.0050 | 0.991 |
| `claude-haiku-5-5` (Go) | $0.00095 | $0.95 | $0.0038 | 0.991 |
| `deepseek-flash`, thinking off | $0.0019 | $1.92 | $0.011 | 0.991 |
| `deepseek-v4-pro`, thinking off | $0.0082 | $8.24 | $0.048 | 0.944 |
| `kimi-k2.6` (Go) | $0.011 | $10.60 | $0.035 | 0.815 |
| `grok-4.3`, reasoning none | $0.012 | $12.02 | $0.045 | 0.685 |

Measured through the service since (RUNBOOK 1z, [below](#with-a-real-model)),
on 1s's 117 parts with the cache's own share: $0.0015 a conversation for
deepseek-flash and $0.0052 for deepseek-v4-pro. Claude's row is not what
its runs had: they had 0.9% of their prompt tokens cached, not nine in
ten — Anthropic's API caches only what a request marks, and the
benchmark marks nothing — which is $0.0037 a conversation, its "none
cached". The service marks its requests since v95
([below](#a-conversations-prefix-kept-for-its-providers-cache-v95)); what
that is served through OpenCode Go has not been measured.

The model is the whole of the variable cost. The service's own is three orders
of magnitude below it: one process here does ~20 turns a second on two vCPUs it
shares with its database and its load (below) — at an assumed $0.04 a vCPU-hour,
about $0.000001 a turn. What usually dominates a real deployment's unit cost is
neither: it is the human handling an escalation (tests/test_serving.py's cost
inversion), which is why every escalation is an outbox ticket the ledger can be
joined to.

### 7. The stack, and why

| part | choice | why |
|---|---|---|
| API | FastAPI 0.162, Pydantic 2, uvicorn | typed bodies → validation and the OpenAPI document from one source; a turn as a coroutine — a model call awaited, its transactions in a bounded thread pool — so the benchmark's synchronous tools and store run unchanged and a waiting turn holds no thread; every other handler synchronous, in the same pool |
| model calls | httpx (async) | the benchmark's backends build each request and read each answer; the service sends it from a coroutine over connections kept alive, as urllib would have sent it — the same body, headers and errors |
| data | SQLAlchemy 2.1 Core, psycopg 3 | explicit SQL, no ORM state to go stale between a model call and a write; one schema for SQLite and PostgreSQL |
| database | PostgreSQL 16; SQLite 3 (WAL) | row locks, snapshot reads and JSONB; SQLite for a laptop and the tests |
| migrations | Alembic | revisions generated from the schema, checked against it |
| metrics | prometheus-client | the counters an operator alerts on, one registry per app |
| packaging | Docker (python:3.12-slim, non-root, the CLI as entrypoint), Compose, Docker Hub | one image, one command to PostgreSQL + migration + API; `docker run` from the registry for amd64 and arm64 |
| CI | GitHub Actions | the benchmark on 3.10–3.13 with no dependencies; the service on 3.12 against a PostgreSQL service container; the image built and run; published when all of it passes |

---

## Measured

`scripts/load_test.py`: uvicorn in its own process, real HTTP, the mock model,
customers from a `synthetic:50` world (300 customers). Half the turns read (where
is my order), half write (a voucher, or a human: an insert under the customer's
lock and an outbox ticket), each turn 3–4 model calls and 2–3 tool calls. On
**2 vCPUs shared by the load generator, the server and PostgreSQL 16** (local
socket), Python 3.12, 2026-10-31 — v75 before its last two fixes (#65, #66),
which add no statement to a turn shorter than 20 seconds; one run each, and
repeats of one configuration differed by up to 8%.

| database | server processes | tenants | clients | model latency | turns/s | turn latency p50 / p95 / p99 (ms) | write tool call p50 / p99 (ms) | replay |
|---|---|---|---|---|---|---|---|---|
| SQLite | 1 | 1 | 1 | 0 | 32.6 | 26 / 47 / 55 | 5 / 11 | 420 identical |
| PostgreSQL | 1 | 1 | 1 | 0 | 15.5 | 61 / 87 / 104 | 12 / 19 | 420 identical |
| SQLite | 1 | 1 | 16 | 0 | 31.5 | 142 / 1,961 / 3,348 | 5 / 939 | 1,265 identical |
| PostgreSQL | 1 | 1 | 16 | 0 | 19.6 | 741 / 1,120 / 1,288 | 227 / 575 | 1,263 identical |
| PostgreSQL | 1 | 16 | 16 | 0 | 20.8 | 699 / 1,057 / 1,199 | 150 / 305 | 1,264 identical |
| PostgreSQL | 2 | 1 | 16 | 0 | 27.7 | 541 / 780 / 944 | 161 / 387 | 1,265 identical |
| PostgreSQL, one customer | 1 | 1 | 16 | 0 | 17.7 | 506 / 2,072 / 3,513 | 792 / 3,452 | 1,266 identical |
| SQLite, one customer | 1 | 1 | 16 | 0 | 26.2 | 170 / 2,371 / 4,130 | 8 / 343 | 1,266 identical |
| PostgreSQL | 1 | 1 | 32 | 400 ms | 12.2 | 2,408 / 3,205 / 3,523 | 16 / 93 | 1,262 identical |
| PostgreSQL | 1 | 1 | 64 | 400 ms | 12.1 | 4,822 / 6,430 / 7,532 | 18 / 94 | 1,925 identical |
| PostgreSQL, gate 64 | 1 | 1 | 64 | 400 ms | 17.0 | 3,035 / 5,966 / 8,140 | 1,207 / 6,190 | 1,926 identical |

What it says:

1. **The service's own cost of a turn, unloaded: 26 ms on SQLite, 61 ms on
   PostgreSQL** — 68.6 statements in 9 transactions for a turn of this kind
   (counted), which SQLite answers in process and PostgreSQL over a socket.
   Next to a model call (hundreds of milliseconds to seconds) it is small; next
   to each other it is why PostgreSQL should be near the service.
2. **One process is CPU-bound, at ~20 turns a second here.** Read tool calls,
   which take no lock, wait ~107 ms at 16 clients: Python's interpreter lock and
   two shared cores, not the database. A second process gives +41% on the same
   two cores; on separate cores it scales with processes, because every piece of
   state two processes share is in the database (the lease, the locks, the
   ledger).
3. **SQLite has one writer**: faster at one client, and a long tail at 16 —
   p99 3.3 s against PostgreSQL's 1.3 s. It is for one machine.
4. **Contention where it was designed to be.** Sixteen clients on one customer
   write one at a time (write p99 3.5 s), while their reads do not wait; the
   tenant's single id counter is visible but not yet the limit (the same load
   over 16 tenants: write p99 575 → 305 ms, +6% turns) — v79 removes it
   (below).
5. **With a model's latency, the provider gate is the limit, as configured.**
   16 calls in flight at 400 ms is 40 calls a second, ~13 turns: measured 12.2
   at 32 clients and 12.1 at 64, the extra clients waiting at the gate (p50
   2.4 s → 4.8 s) rather than overrunning the provider. Widened to 64 the
   process is CPU-bound again (17.0), and the one lock every write of a tenant
   shares shows: a write holds the tenant's id counter from its first new id to
   its commit, and with 64 threads on two cores that hold stretches — writes
   p50 1,207 ms, reads (no lock) 145 ms, 64 clients on 64 different customers.
   v79 removes that lock (below): writes 346 ms at the median.
6. **Under all of it, every tool call replayed identically.**

### Ids without the tenant's lock (v79)

The table above was measured with a counter row per tenant: a write that made
a row took the tenant's next id with an `UPDATE` in its own transaction, and
held that row's lock to its commit — so every write of a tenant that created
a row, any customer's, waited for every other. Since v79 PostgreSQL gives each
tenant a sequence, which hands out its next value at once and holds nothing
(`store.id_sequence`; migration 0002 makes one for each tenant already there).
Measured on the same two vCPUs, 2026-10-31: the old code and the new
alternating, three runs of each (median, and the range):

| PostgreSQL, one process | ids from | turns/s | write tool call p50 / p99 (ms) | read p50 (ms) | turn p95 / p99 (ms) |
|---|---|---|---|---|---|
| 1 tenant, 16 clients | the counter row | 19.3 (17.7–19.6) | 217 / 507 | 112 | 1,128 / 1,434 |
| | a sequence | 18.7 (17.9–19.1) | 170 / 329 | 120 | 1,119 / 1,271 |
| 16 tenants, 16 clients (one run each) | the counter row | 18.6 | 173 / 350 | 119 | 1,168 / 1,380 |
| | a sequence | 19.7 | 158 / 352 | 116 | 1,112 / 1,251 |
| 1 tenant, 64 clients, 400 ms model, gate 64 | the counter row | 15.0 (14.9–15.5) | 1,446 / 5,765 | 153 | 6,513 / 8,120 |
| | a sequence | 16.4 (16.3–17.6) | 346 / 672 | 247 | 4,352 / 4,722 |

What it says:

1. **The counter was the cost.** One tenant now writes as sixteen did (170 /
   329 ms, against sixteen tenants' 158 / 352) where it paid 217 / 507; sixteen
   tenants, each of which had a counter of its own already, did not change.
2. **Where it showed most, it is gone.** At 64 clients on 64 customers a write
   waited 1,446 ms at the median and now takes 346; its p99 went from 5.8 s to
   0.7 s; a turn's p99 from 8.1 s to 4.7 s; and the process does 9% more turns,
   the two ranges apart.
3. **The process is CPU-bound now, everywhere.** Reads, which never waited for
   the counter, got slower at 64 clients (153 → 247 ms): the writes no longer
   sit idle on a lock, so more of them share the two cores at once; at 16
   clients the throughput is within noise. The next limit is the interpreter
   and the cores: a second process (+41%, above) — and, this said, the model
   calls off the worker threads, which v80 measured to be the wrong next step:
   the CPU a turn spends was the limit, and most of it was avoidable (below).
4. **Nothing else moved.** Every run replayed identically (3,791 to 3,808 calls
   a configuration), no conflict was retried, every request was answered 200,
   and the parity test's 313 tasks on PostgreSQL still name every row as the
   benchmark does.

### Where a turn's CPU went (v80)

v79 left one process CPU-bound everywhere, and its list put the model calls
off the worker threads next. That would not have moved this limit: an async
model call lets a process hold more turns that are waiting, and spends as much
CPU on each. So v80 measured where a turn's CPU goes, and took most of it out.
The load test now reads the CPU the server used, its own and the whole
machine's (Linux, `/proc`), and divides by the turns served.

**Where it went.** At 16 clients a turn cost the server 49.5 ms of CPU and the
machine 76: PostgreSQL and the system ~21, the load generator ~6. The same
turns run one at a time in the server's own process, without HTTP or
contention, cost 34 ms. cProfile on those, with a CPU clock (its call counts
exact, its times inflated by its own cost), and the service's sampler on the
server under load (`GET /v1/admin/profile`, Operating it) found:

- **SQLAlchemy built every statement anew**, 60.4 a turn. Building one — each
  value coerced into a parameter, the statement's cache key computed again —
  cost more CPU than its round trip: 290–380 µs a statement, against 160 µs
  for the same statement built once with named parameters and 80 µs through
  psycopg alone (this machine, one statement at a time).
- **Each tool call read its customer's slice again**: eleven to twelve of those
  statements, for each of 2.1 calls a turn, whether or not her world had
  changed since the call before.
- **`copy.deepcopy` of a slice** took 360 µs for 16 rows, most of it rebuilding
  SQLAlchemy's column names — a subclass of `str` — one key at a time.
- **A ping before every transaction** (`pool_pre_ping`), 8.4 a turn: ~80 µs of
  CPU and ~120 µs of wall time each.

**What changed** — nothing a turn does:

1. Statements are built once, with named parameters, and rows are read by
   position into plain `str` keys (`store.py`, `runtime.py`).
2. A customer's slice is kept by the write it was read at (`store.Slices`).
   Every change to her world advances her `write_seq` in the transaction that
   makes it, so a call that finds it where a slice was read uses that slice —
   the same rows and versions, by construction — and runs its tool on a copy.
   It relies on nothing else writing the world tables: nothing in the service
   does, replay reports a row changed behind its back, and
   `PASAR_SLICE_CACHE=0` turns it off where another system does.
3. A slice is copied as what it is, rows of plain values, not by `deepcopy`
   (`copy_world`).
4. A pooled connection is checked by its socket — a session the server ended
   leaves it readable — and pinged only after ten seconds idle.
5. The mock agent counts its tool schemas' tokens once a list, not once a call:
   a cost of the load test, not of the service.

A turn is 42.8 statements now, in the same 8.3 transactions, with no ping on a
connection in use; one at a time in-process it costs 12.4 ms of CPU (16.8
without the kept slice). Measured on the same two vCPUs, 2026-10-31: v79's
code and v80's alternating, three runs of each (median, and the range); "no
kept slice" is v80 with `PASAR_SLICE_CACHE=0`.

| one process | code | turns/s | the server's CPU a turn (ms) | the machine's (ms) | turn p50 / p95 / p99 (ms) | write tool call p50 / p99 (ms) | read p50 (ms) |
|---|---|---|---|---|---|---|---|
| PostgreSQL, 1 client | v79 | 14.7 (14.1–15.0) | 44.6 (44.0–46.1) | 63.7 | 63 / 97 / 118 | 13 / 22 | 10 |
| | v80 | 27.1 (25.8–29.5) | 19.3 (18.0–19.8) | 33.1 | 34 / 46 / 52 | 3 / 6 | 1 |
| SQLite, 1 client | v79 | 28.9 (28.7–31.4) | 31.8 (29.4–32.3) | 34.4 | 31 / 48 / 59 | 6 / 12 | 5 |
| | v80 | 73.5 (68.8–80.9) | 11.4 (10.3–12.2) | 13.3 | 11 / 21 / 27 | 1 / 2 | <1 |
| PostgreSQL, 16 clients | v79 | 18.7 (17.8–18.7) | 49.5 (49.4–51.7) | 76.3 | 778 / 1,130 / 1,336 | 176 / 335 | 122 |
| | v80 | 42.1 (38.4–43.0) | 19.4 (19.3–21.4) | 36.6 | 330 / 505 / 618 | 34 / 104 | 11 |
| | v80, no kept slice | 33.7 (33.1–34.6) | 24.7 (24.3–25.3) | 46.0 | 426 / 619 / 740 | 90 / 187 | 61 |
| PostgreSQL, 64 clients, 400 ms model, gate 64 | v79 | 16.5 (16.0–16.6) | 52.2 (51.5–54.9) | 88.0 | 3,266 / 4,472 / 4,871 | 342 / 676 | 254 |
| | v80 | 28.7 (28.3–30.3) | 21.1 (20.4–22.4) | 56.2 | 1,686 / 2,154 / 2,356 | 22 / 166 | 12 |
| | v80, no kept slice | 25.6 (24.6–27.2) | 27.4 (25.2–28.0) | 65.3 | 1,940 / 2,644 / 2,926 | 113 / 395 | 80 |

What it says:

1. **A turn costs the server three fifths less CPU, and one process does about
   twice the turns.** At 16 clients, 19.4 ms of CPU a turn where it was 49.5,
   and 42.1 turns a second where it was 18.7; at 64 clients with a model's
   latency, 28.7 where it was 16.5 — no range overlapping its counterpart's.
   Alone, a turn takes 34 ms on PostgreSQL where it took 63, and 11 on SQLite
   where it took 31. The machine's CPU a turn halved too: PostgreSQL runs 30%
   fewer statements and no pings.
2. **The latencies followed.** A read tool call takes no lock; at 16 clients it
   waited 122 ms at the median — for the interpreter, not the database — and
   now takes 11. A write took 176 ms and takes 34; a turn 778 and 330 (p99 1,336
   and 618). At 64 clients a turn's median halved, 3.3 s to 1.7, of which the
   model's three or four calls are 1.2–1.6 s.
3. **Keeping the slice is a sixth of the CPU saved, and most of a write's time
   under its lock.** Without it a turn costs 24.7 ms and the process does 33.7
   turns a second. A write reads its customer's slice after it takes her lock;
   kept, it reads one row there instead of twelve tables, and holds the lock
   34 ms at the median instead of 90 — the time her other conversations' writes
   wait.
4. **What is left is mostly the statements.** In two profiles of v80 at 16
   clients (1,200 turns, 10 ms looks), a turn's tool calls are 29% of its CPU —
   reading a slice, on the quarter of the calls that do, 7%; recording the
   call, 6% — and its other steps (the model calls with their ledger rows, its
   first and last transactions) 47%; the event loop and HTTP 7.5%. The next
   cuts are fewer statements a step, and a second process (+41%, above); with a
   real model, the cap on turns at once (v81, below).
5. **Nothing else moved.** Every one of the 30 runs replayed identically (840 to
   1,264 calls each), no conflict was retried, and every request was answered
   200; the 313 reference solutions leave the world and the action log as the
   benchmark's episodes do, on both databases, with the slice kept.

The profiler that found it is the operator's too (Operating it). Its first
version put 93% of the CPU on the database driver's wait, where a thread waits
and spends none ([WHAT_FAILED #68](WHAT_FAILED.md)); what it charges now is
checked against threads whose CPU is known.

### Turns that wait without a thread (v81)

Through v80 a turn ran on a worker thread from its first transaction to its
last and held it through every model call, so a process admitted no more turns
than it had threads. With a real model — two or three seconds a turn — that
cap, not the CPU, came first (v80, above). v81 makes a turn a coroutine.

- **A turn** (`Turn.arun`) runs each of its transactions — the customer's
  message, a model call's record, a tool call, the last — in a worker thread
  for the milliseconds it takes, the same code as before, and awaits the
  seconds between them; its lease's heartbeat is a task. A process holds as
  many waiting turns as it admits — `PASAR_MAX_CONCURRENT_TURNS`, 256 by
  default where it was 48 — on `PASAR_THREADS` threads.
- **A model call is awaited.** The benchmark's backends build a request
  (`request()`) and read an answer (`parse()`) apart from sending it; `chat()`,
  what the benchmark's runs call, is `parse(_post(*request()))` as before. The
  service sends the same request from a coroutine, with httpx over
  connections kept alive (`models.Transport`): the body byte for byte, the
  headers, the errors and which of them are retried, no redirect followed —
  `test_transport` sends one through urllib and httpx side by side.
- **One limit for threads and coroutines** (`resilience.Slots`): the provider
  gate and the admission count both against the same slots, and a release
  wakes whichever waits.
- **Running turns have threads of their own.** An admitted turn's
  transactions take turns on `PASAR_THREADS` threads apart from every other
  handler's, so a burst of new requests never queues in front of the turns
  that hold leases and slots (a test takes every other thread for three
  seconds; a running turn still finishes in 0.6).
- **The event loop's lag is a metric** (`pasar_event_loop_lag_seconds`): every
  waiting turn's next step is a callback on the one loop. The load test
  reports it, and the server's own time of each turn beside the client's.

Measured on the same two vCPUs, 2026-11-01, PostgreSQL, one process: v80's
code and v81's alternating, one to three runs of each (median, and the range);
"a mock call ±30%" is the mock's latency strayed as a provider's does
(`--mock-jitter 0.3`), and "arriving over 20 s" each client's first turn sent
at a random moment of the first twenty seconds (`--ramp-s 20`).

| PostgreSQL, one process | code | turns/s | the server's CPU a turn (ms) | turn p50 / p95 / p99 (ms) | write tool call p50 / p99 (ms) | threads, peak | memory, peak (MB) |
|---|---|---|---|---|---|---|---|
| 1,000 clients arriving over 20 s, a 10 s mock call ±30% | v80, 1,000 threads | 15.4 (15.2–15.7) | 28.1 (25.0–31.1) | 33,452 / 49,337 / 57,457 | 12 / 379 | 1,984 | 261 |
|  | v81 | 16.4 (16.4–16.5) | 24.1 (23.4–24.8) | 32,341 / 46,212 / 52,195 | 6 / 248 | 94 | 179 |
| 1,000 clients at once, every mock call 10 s | v80, 1,000 threads | 17.9 (17.7–18.0) | 24.9 (24.6–25.1) | 31,065 / 48,117 / 52,195 | 27 / 576 | 2,005 | 262 |
|  | v81, one pool for all | 17.6 | 24.3 | 31,170 / 58,652 / 60,964 | 16 / 312 | 69 | 179 |
|  | v81 | 17.5 (17.3–17.7) | 25.1 (23.7–26.5) | 31,398 / 57,765 / 60,298 | 22 / 529 | 110 | 179 |
| 200 clients, 600 ms a mock call | v80, 64 threads | 26.8 (26.3–27.3) | 19.7 (19.6–22.0) | 6,127 / 6,767 / 7,143 | 11 / 349 | 133 | 112 |
|  | v80, 256 threads | 34.6 (32.0–34.9) | 22.3 (22.0–24.2) | 4,351 / 6,526 / 7,542 | 83 / 296 | 393 | 137 |
|  | v81 | 35.0 (31.1–35.4) | 21.8 (21.1–23.9) | 4,510 / 6,639 / 8,180 | 124 / 428 | 98 | 122 |
| 16 clients, no model latency | v80 | 46.4 (40.0–46.9) | 18.0 (17.6–20.4) | 303 / 449 / 540 | 32 / 89 | 37 | 92 |
|  | v81 | 44.5 (43.4–48.1) | 18.3 (17.0–18.9) | 297 / 490 / 603 | 24 / 94 | 21 | 92 |
| 64 clients, 400 ms a mock call, gate 64 | v80 | 31.0 (28.5–31.7) | 20.1 (19.4–22.3) | 1,553 / 2,116 / 2,394 | 22 / 111 | 133 | 104 |
|  | v81 | 31.0 (27.6–32.7) | 19.9 (19.1–24.3) | 1,541 / 2,113 / 2,303 | 19 / 140 | 49 | 100 |


What it says:

1. **What v81 removes is threads, and the cap they set.** At 200 clients and
   600 ms a model call, v80 on 64 threads ran 64 turns and queued the rest — a
   turn took 1.9 s on the server and 6.1 s for its client — and did 26.8 turns
   a second; given 256 threads it did 34.6, on 393 of them. v81 does 35.0 on its
   64, with 98 threads in all. At 1,000 customers waiting on a ten-second model,
   arriving over twenty seconds with calls of 7 to 13, v81 serves 16.4 turns a
   second on 94 threads and 179 MB where v80 served 15.4 on 1,984 threads and
   261 MB — at less CPU a turn (24 ms against 28: two thousand threads are not
   free) and with shorter turns (p95 46 s against 49, p99 52 against 57).
2. **Nothing lost where the CPU is the limit.** At 16 clients with no model
   latency, and at 64 with 400 ms, v81 is within its runs' noise of v80 (44.5
   turns a second and 46.4; 31.0 and 31.0).
3. **All at once is a first-come queue's worst case.** With 1,000 clients
   started together and every call exactly ten seconds, the throughput is the
   same (17.5, 17.9), but v81's p95 is 58 s against v80's 48, and the server's
   own time of a turn says the same (55 s and 46): the turns come back in waves,
   each wave queues for the threads in the order it arrived, and a latency
   that never varies hands the next wave back in that order — the same turns
   last every time — where v80's thousand threads, scheduled by the operating
   system, shuffle it. A pool of its own for running turns does not change it
   (58.7 s with one pool for all), the loop's lag does not add up to it (p99
   0.5 s), and 16 threads made it longer (70 s). Arrivals and latencies that
   vary, as a real model's do, undo it: row one ([WHAT_FAILED #69](WHAT_FAILED.md)).
   The same herd at 200 clients leaves v81's p99 a little long (8.2 s against
   7.5).
4. **The loop keeps up.** Its lag is 1–10 ms at the median everywhere; its p99
   is 25–250 ms at 16 and 64 clients and 500 ms at 200 and 1,000, where 4–10%
   of its timers ran more than 100 ms late.
5. **Nothing else moved.** Every run replayed identically, every turn the
   server answered was a 200, and the parity test's 313 tasks still match on
   both databases. At the staggered thousand the load generator lost 5–11 of
   3,000 requests, on both versions — "server disconnected", uvicorn closing a
   connection idle 5 s as a client starved of its own CPU sent on it — and
   counted none; the server now keeps an idle connection 75 s
   (`PASAR_KEEP_ALIVE_SECONDS`), and the load test counts every request it
   loses — run again, v81 lost none of 3,000 where v80, still at 5 s, lost 16
   (#69).

### One limit for the deployment (v82)

A process is limited by its CPU alone since v81, so more turns come from more
processes — `serve --workers N`, or replicas behind a load balancer — and
through v81 every limit was a process's own: N processes allowed a tenant N
times its rate, a provider N times the calls it takes at once, and had N
breakers, each of which had to see a provider fail before it stopped calling
it. v82 shares them through the database the processes already share
(`limits.py`). `PASAR_LIMITS=auto`, the default, shares them on PostgreSQL and
keeps them each process's own on SQLite, one machine's file (below), unless
`serve --workers N` runs several processes on it, which share them;
`deployment` and `process` say which outright, `process` being v81's.

- **Who is serving.** Each process writes its row of `service_nodes` as it
  starts and every `PASAR_HEARTBEAT_SECONDS` (5), saying until when to count
  it: three of its own heartbeats on. One that shuts down deletes its row,
  after any heartbeat in flight and waiting at most 5 s for the database; one
  that dies stops being counted 15 s on.
- **A provider's calls, shared out.** Each process takes its share of
  `PASAR_PROVIDER_CONCURRENCY` by its rank among the rows — 16 over three
  processes is 6, 5 and 5 — with no statement a call. A share that shrinks
  takes no slot from a call that holds one (`Slots.resize`).
- **A tenant's bucket, one for all.** One row a tenant (`rate_limits`) and one
  statement a request, on the database's clock: the bucket holds requests,
  drains at the rate a second, and admits while, drained to now, it holds at
  most burst − 1 (GCRA, counted in requests). Sent through psycopg on a pooled
  connection in autocommit, a request's check costs about 100 µs of CPU
  (99–105), where through SQLAlchemy a statement of its shape cost 208. In
  requests and not seconds, so that processes with other settings agree on
  what a bucket holds: during a rolling change of `PASAR_RATE` each admission
  adds one whoever makes it, and the deployment admits no more than the
  larger burst and the faster rate allow together; a bucket filled under a
  slower rate drains at the new one at once. The bucket's time never moves
  back, so that two requests that waited on each other's lock never drain it
  twice. A refusal is remembered until the time it gives — the bucket only
  drains with time — so a client sending past its limit as fast as it can
  costs the database a statement for each request that arrives as a refusal
  runs out, not one a request.
- **A breaker's opening, for all.** A process whose breaker opens writes until
  when (`provider_breakers`), and the others hold theirs open as long — each
  opening once, so that a call there that succeeds after still closes it. And
  a call is not sent, nor sent again, while its provider's breaker is open —
  opened while it waited for its slot or its backoff, here or elsewhere — and a
  call the breaker stops is not counted the provider's failure.
- **Heard at once on PostgreSQL.** A join, a leave or an opening is a NOTIFY;
  each process LISTENs on a connection of its own, out of the pool, and counts
  again when it hears. On SQLite, or behind a pooler in transaction mode that
  drops notifications, the next heartbeat carries it.
- **Nothing worth a disk write.** The three tables are UNLOGGED on PostgreSQL:
  a commit that wrote only to them does not wait for the log to reach the
  disk, and after a crash they start again empty — every bucket full, every
  process back at its next heartbeat, every breaker closed.
- **A database not yet migrated** to 0003, or a statement that fails: a v82
  process keeps each limit its own, as v81 did — a tenant's bucket for 5 s at
  a time, then the database asked again — and says so, in its log, in
  `pasar_limits_errors_total` and in `GET /v1/admin/nodes`. A database that
  does not answer at all is waited on for 2 s (v83), and then the same.
- **What stays a process's own** is what one process holds: its turns at once
  (`PASAR_MAX_CONCURRENT_TURNS`) and its threads.

`scripts/limits_check.py` measures it: two servers on one PostgreSQL database,
each client talking to one of them, in front of a stand-in provider — an
OpenAI-compatible server on the same machine that answers as the mock agent
does, after 400 ms ±30%, and counts what it is sent. Each part ran with every
limit a process's own and with them shared, on the same two vCPUs,
2026-11-01; the ranges are the runs', made as the last fixes went in (#71) —
none of which changes what a part measures: under one setting a bucket kept
in seconds and one kept in requests admit the same requests.

| two servers, one database | each limit the process's own (`PASAR_LIMITS=process`, as v81) | shared (`deployment`, v82) |
|---|---|---|
| ***A provider that takes 8 calls at once***, and refuses past it (429), each server told 8; 32 clients for 30 s; seven runs | | |
| calls in flight, the two servers together, at most | 16 | 8 |
| calls the provider refused | 862–910 of 1,450–1,504: 59–61% | none, of 605–614 |
| turns answered | 116–127: 3.9–4.2 a second | 191–194, every one: 6.4–6.5 a second |
| turns that ended unanswered | 250–291 | none |
| an answered turn, p50 / p95 (s) | 2.9–3.1 / 4.0–4.2 | 4.9 / 6.4–6.7 |
| ***A tenant allowed 5 requests a second***, bursts of 5; 8 clients as fast as they can for 10 s; five runs | | |
| requests admitted | 104–106: 10.4–10.6 a second | 52–53: 5.2–5.3 a second, of the 55 allowed |
| requests answered, 200 or 429 | 7,063–9,172 | 7,700–10,086 |
| ***A provider that fails every call*** (503), 45 s; 14 clients on one server, 1 on the other, 16 calls at once allowed; five runs | | |
| calls sent to it | 59–62 | 33–38 |
| … by the light server | 18 | 3–8 |
| the light server's breaker | opened by its own failures, 2.3–4.1 s after the other's | held open for the other's, 11–16 ms after it opened |
| the light server's turns fail fast from | 4.0–6.1 s | 2.1–2.9 s |
| ***Processes coming and going***, heartbeats 5 s apart; five runs | | |
| one killed (SIGKILL): the other takes the whole limit | — | 14.9–15.1 s on |
| one started: counted by the other | — | 0.05 s after it is ready |
| one stopped (SIGTERM): counted out | — | 0.05–0.09 s on |

What it costs one process — the load test, alternating, three runs on
PostgreSQL and two on SQLite (median, and the range):

| one process | each limit its own | shared |
|---|---|---|
| PostgreSQL, 16 clients, no model latency: turns a second | 46.3 (40.6–47.2) | 46.0 (40.8–48.6) |
| … the server's CPU a turn (ms) | 17.8 (17.4–20.4) | 17.6 (16.7–20.1) |
| SQLite, 1 client: turns a second | 72.1 (71.8–72.4) | 68.3 (66.3–70.3) |
| … the server's CPU a turn (ms) | 11.4 (11.4–11.4) | 12.0 (11.8–12.1) |

What it says:

1. **Limits that are each process's own are no limit for the deployment.**
   Each server kept to its 8, and together they had 16 calls in flight at a
   provider that takes 8. The provider refused 59–61% of their calls, and the
   turns those calls belonged to — tried three times, refused each time —
   ended unanswered: 250–291 of them, against 116–127 answered. With the limit
   shared, the two never had more than 8 in flight, the provider refused
   nothing, and every turn was answered, at the rate the provider allows:
   6.4–6.5 a second against 3.9–4.2. An answered turn took longer, 4.9 s at the
   median against 2.9–3.1, because it waited for a slot instead of being
   refused one. In one of four earlier runs — the gate then still counted a call its
   breaker stopped as the provider's failure — breakers opened on the
   refusals and stayed open: the provider was hardly called, refusing 29 of
   573, and 3,075 turns were turned away unanswered at once, each sent again
   as soon as it came back.
2. **A tenant's rate is the tenant's, whichever server it reaches.** At 5 a
   second with bursts of 5, each server admitted its own 52–53 in ten seconds —
   10.4–10.6 a second between them; sharing the bucket they admitted 52–53, of
   the 55 the rate allows. The refusals cost no statement each: about as many
   requests were answered in the ten seconds, 7,700–10,086, as with each
   server's own bucket in memory (7,063–9,172).
3. **A provider that fails for one server fails for the other.** With every
   call failing, the heavy server's breaker opened 1.9–2.4 s in, and the light
   one held its own open 11–16 ms later; its turns failed fast from 2.1–2.9 s.
   With a breaker of its own it had to see five of its own calls fail first,
   three attempts each, and opened 2.3–4.1 s after the other, its turns
   failing fast from 4.0–6.1 s. The deployment sent the dead provider 33–38
   calls where it sent 59–62; most of them were the heavy server's calls in
   flight as the outage began, which no breaker stops. When the openings
   ended, 30 s on, the first trial to fail opened the other server's breaker
   again within 10–90 ms.
4. **A process's count follows the others.** One killed with no word stopped
   being counted 14.9–15.1 s on — three heartbeats of 5 s — and the other then
   took the provider's whole 8; one started or stopped was counted at once,
   within 0.1 s (LISTEN/NOTIFY).
5. **One process pays nothing it can see on PostgreSQL**: 46.0 turns a second
   with the limits shared against 46.3, and 17.6 ms of the server's CPU a turn
   against 17.8, inside the runs' noise — a request's statement is 104 µs, 0.6%
   of a turn. On SQLite, where the statement is a write transaction of its
   own, half a millisecond of a turn's 11.4: 68.3 turns a second at one client
   against 72.1. Every run replayed identically.

What sharing does not do:

- **A share follows the count, not the load.** A process with more turns
  waiting than its share does not borrow the slots another leaves idle; with
  clients spread unevenly over the processes, the deployment calls its
  provider less than it may. (Roadmap.)
- **While the count changes**, the deployment can exceed a provider's limit
  by a process's old share, for as long as the calls begun under it take: a
  share that shrinks waits for its calls to finish, and the others learn of a
  new process when it starts. Past `PASAR_PROVIDER_CONCURRENCY` processes each
  still takes one slot, more than the limit.
- **Each process makes its own trial call** when an opening ends — two
  servers, two trials — and the first to fail opens it again for the others.
- **A rolling change of the settings admits at the looser.** Two processes on
  one bucket, one at 10 requests a second and one at 1, admitted 139 in ten
  seconds where the faster allows 140 and the slower 50: the bucket drains at
  the rate of whichever process writes it, and the one with the faster rate
  writes it most. A rate raised while a burst is cut can be had at once from
  both: a client that chose its process, filling the bucket through the one
  with the larger burst and leaving it to the faster to drain, got 133 where
  the settings allowed 110 and 50 — the larger burst and the faster rate
  together.
- **A request's check is a statement.** On PostgreSQL, 104 µs of CPU and a
  round trip: no difference outside the load test's noise. On SQLite it is a
  write transaction of its own, and SQLite has one writer: half a millisecond
  of a turn's 11.4 at one client, and a wait behind every long write — while
  a tenant of 4,000 customers was made, in one 5–7 s transaction, a client
  got 91 answers in place of 562 (#71). So on SQLite each limit is a
  process's own unless `PASAR_LIMITS=deployment` says otherwise, for several
  processes on one machine's file.

### A database that goes silent (v83)

Through v82 nothing the service asked PostgreSQL had a bound on its own side.
A database that stops answering — a stalled disk, a frozen VM, a failover not
made yet, a partition — does not close its connections: a stopped server's
kernel still acknowledges what it is sent, and behind a partition TCP
retransmits for a quarter of an hour. Every request waited as long, holding
its thread, its connection and its turn's slot; so did every request after
it, until the threads and the pool ran out; and `/readyz`, which asks the
database, waited with them, so a balancer went on sending traffic. v83 bounds
every wait by one setting, `PASAR_DB_TIMEOUT` (10 s), and stops waiting
altogether once the database has been seen not to answer (store.py):

- **What the server can end, it ends**: a statement at 80% of the timeout
  (`statement_timeout`, 8 s), the connection kept; a session left idle inside
  a transaction at three times it.
- **What it cannot, the service does.** A connection lent from the pool is
  back within the timeout or a watchdog thread shuts its socket down, and the
  statement waiting on it raises at once — a stopped server ends nothing. A
  new connection is made within 5 s or not at all (`connect_timeout`), a free
  one is waited for as long as the timeout, and the kernel gives up on a peer
  gone silent (keepalives from 10 s, `tcp_user_timeout`).
- **Not waited on twice.** Once a connection lent for the whole timeout has
  had to be shut down, or one could not be made, the database is taken to be
  silent: a checkout is refused at once, before it waits for a connection or
  makes one — but for one at a time, a second after the last (sooner after
  one that failed at once, a connection refused by a database restarting),
  that tries it for real (a request, a heartbeat, a lease being given back),
  admitted whole: its wait, a connection it makes, a dead one it finds and
  replaces. The first connection that answers in time ends it. A shorter
  deadline's shutdown — a readiness probe's 2 s, a rate limit's — says only
  that the database is slower than that, and a connection refused with a
  FATAL — too many connections, a password — is the server answering:
  neither refuses anything.
- **Answered, not hung**: 503 `database-unavailable`, `Retry-After: 5`, counted
  in `pasar_database_unavailable_total{why}` — the server's timeout, a
  connection, the pool, or refused while silent — with `pasar_database_silent`
  saying when it is; logged as one line a minute, and one as it stops and
  starts answering, not a traceback a request. A conflict that is tried again
  (a serialization failure, a deadlock — operational errors to psycopg) is not
  one, nor a limit a statement runs into; only a connection's failure, the
  server's resources, an operator's intervention and a system error are
  (SQLSTATE classes 08, 53, 57, 58). Nor is a table SQLite does not have,
  which SQLite calls operational too.
- **A turn the database failed asks it nothing more**: not to record the
  failure, not to give back its lease — each would wait as long again. The
  lease is given back once the database answers, by a thread that tries every
  2 s or by the conversation's next turn on that process, in the transaction
  that takes its own; not a minute on, when it would expire. So is a lease
  whose own transaction went unanswered, in case its COMMIT was heard.
- **An Idempotency-Key is not held through an outage.** A request the
  database did not answer has its key forgotten once it answers again, so
  that the request can be sent again under it, as `Retry-After` says; and an
  answer the database did not take under its key is sent all the same, and
  kept once it does. Since v84, a turn whose end the database wrote — the
  answer lost on its way back — keeps the turn's answer under its key
  instead, so that the retry gets the turn back rather than running it again.
- **`/readyz` answers within 2 s** whatever the database does, on a connection
  of its own, so that a pool busy with requests is not taken for a database
  that does not answer — and through the pool while the database is taken to
  be silent, where it is refused at once or is the trial that ends it.
- **An operator's work is not bounded**: making a tenant, a replay, `gc` —
  long by design — lift the statement timeout for their transactions
  (`deadline(None)`).
- **SQLite**, a file on the machine, cannot go silent; a write that waits out
  its lock (30 s) is answered 503 too.

`scripts/db_stall_check.py` measures it: a server on PostgreSQL, 16 clients
asking about their orders (the mock agent, 200 ms a model call) and trying
again 0.5 s after a 503 or a 409, four new customers a second arriving
whatever the others are answered, and a readiness probe every 0.5 s. Eight
seconds in, every PostgreSQL process is sent SIGSTOP — its sockets open, its
kernel acknowledging, as a database that hangs looks from the other end — and
SIGCONT 30 s later. Two runs of each, on the same two vCPUs, 2026-11-01:

| PostgreSQL stopped for 30 s, under load | v82 | v83 |
|---|---|---|
| the 16 requests the stall caught | 200, after 33.2–33.5 s | 503, after 10.7–10.9 s |
| new customers during it, 120 | each waited, 21.2–21.8 s at the median and up to 36.6, then 200 | each 503, 0.06 s at the median, the longest 12.4 s |
| … still waiting when the database was back | 123 | none |
| the clients trying again during it | none could: each was waiting | 637–650 requests, 0.004–0.005 s at the median, the longest 5.0 s |
| the server's threads, at most | 104–108 (26–28 before) | 49 (29–30 before) |
| `/readyz` | one probe, 30.1–30.5 s, then 200 | 503 from 2.2–2.5 s in, each within 2.0 s |
| … 200 after the database was back | 1.4–1.5 s | 0.24–0.48 s |
| every client answered 200 again, after the database was back | median 0.5–0.9 s, the last 2.9–3.5 s | median 1.2–1.3 s, the last 1.4–1.5 s |
| errors in its log | none | none; seven warnings |
| ***Stopped for 5 s***, shorter than the timeout; one run each | | |
| the 16 requests the stall caught | 200, after 6.3 s | 200, after 6.2 s |
| new customers during it, 20 | each 200, 4.2 s at the median, the longest 6.9 s | each 200, 4.3 s at the median, the longest 6.2 s |
| `/readyz` | one probe, 4.9 s, then 200 | 503 from 2.2 s in, 200 0.26 s after |
| ***Restarted*** (`--restart`: pg_ctl, 3 s down, every session ended); two runs each | | |
| requests during it: the clients', the new customers' | 500 `internal`, 88–94 and 11–12 | 503 `database-unavailable`, 90–96 and 12–13 |
| errors in its log | 238–252 tracebacks | none |
| every client answered 200 again, after it was back | median 1.0–1.1 s | median 1.0–1.1 s |
| … refused after it was back | none | 5 |

What it says:

1. **v82 held everything for as long as the database was gone.** The 16
   requests in flight were answered 200 33 s later, past most balancers' and
   clients' patience, and every customer who came meanwhile joined them: 123
   requests were waiting when the database came back, on up to 108 threads,
   the median new customer for 21 s. Its readiness probe asked the database
   too, waited the 30 s, and said 200: nothing told a balancer anything. At a
   partition's quarter of an hour instead of 30 s, the same, for a quarter of
   an hour.
2. **v83 answers within its timeout, then at once.** The requests the stall
   caught were answered 503 10.3 s after it began — the watchdog's 10 s, and
   the quarter second it looks in — and from then on a checkout was refused
   before it waited. The 120 new customers were answered 503 in 0.06 s at the
   median; those that came in its first ten seconds each waited out their own
   timeout, the longest 12.4 s — the rate limit's 2 s, then its own 10. The
   clients' 637–650 tries were answered in 0.004–0.005 s; the threads went
   from 29–30 to 49, not 108. `/readyz` said 503 2.2–2.5 s in.
3. **It is back as soon as the database is.** A trial runs about once a
   second through the outage; when the database answered, the first answer
   ended the silence — `/readyz` said 200 0.24–0.48 s later — and every
   client's turn was answered within 1.5 s, each taking over the lease its
   cut-off turn had left owed; 4–8 tries in the second before a trial came
   round were still refused. Restarted instead of stopped, it was back as
   soon as v82 — every client answered again 1.0–1.1 s after the database
   was, at the median, but for 5 requests in the moment before a trial came
   round — and answered the restart's requests 503 `database-unavailable`,
   where v82 answered them 500 and logged 238–252 tracebacks.
4. **A shorter stall is waited out**, as before: stopped for 5 s, every
   request waited and was answered 200, the new customers 4.3 s at the median;
   only `/readyz` said 503, from its own 2 s on.
5. **What a 503 costs is the client's.** v82's caught requests were answered,
   late; v83's were not, and a turn cut off by the timeout may have done part
   of its work — the customer's message stored, a tool call made — which the
   next turn sees and the agent carries on from. A client that sends the same
   message again adds it again, under its Idempotency-Key or not: the key is
   forgotten, as a crashed request's would be, a minute sooner — unless the
   turn had finished and only its answer was lost, when the key keeps the
   answer (v84).

What it costs one process — the load test (16 clients, no model latency,
1,000 turns), alternating, three runs each on PostgreSQL; and a bare
transaction, a checkout and a `SELECT 1`, at 8 threads, 15 runs each (median,
and the range):

| one process | v82 | v83 |
|---|---|---|
| turns a second | 40.7 (38.1–41.4) | 40.7 (35.0–41.4) |
| the server's CPU a turn (ms) | 20.3 (19.9–21.8) | 20.3 (20.0–24.2) |
| bare transactions a second, 8 threads | 1,527 (1,398–1,737) | 1,478 (1,311–1,686) |

A turn pays nothing the load test can see; a bare transaction pays 3% at 8
threads, most of it the server arming its statement timer for each statement
(the build the review read paid 6–8.5%, until the watchdog was told of a
connection without a lock). Every run replayed identically.

What it does not do:

- **A trial is a request.** During an outage, one request at a time waits for
  the database — 5 s for a new connection, the timeout for one lent — and is
  answered 503; a second on, the next.
- **Each process finds out for itself.** Two servers on one database each
  wait out a connection before they stop waiting, and each tries it on its own.
- **A database that answers slowly is not silent.** A statement the server
  ends at its timeout is a 503 for that request, the connection kept, and
  nothing else is refused; a connection the watchdog shuts down for a shorter
  deadline neither.
- **A request's own work is bounded like any other.** A usage report
  (`GET /v1/usage`) whose statement takes past 8 s is answered 503; the
  operator's `usage` command is not bounded.

### One statement a step (v84)

A turn of the load test's workload sent PostgreSQL 60.7 statements, each a
round trip: 42.9 that did something, and 17.8 BEGINs, COMMITs and savepoints
around them — counted by the database itself (`load_test.py --statements`,
pg_stat_statements). Most of them were a step's writes, one statement each:
a model call's ledger row, the conversation's counters and lease, the
assistant's message and its event, in a transaction of their own — six round
trips, 3.1 times a turn; a tool call's row, its actions, its message, the
conversation's counters and its event, five more inside the call's
transaction, 2.1 times a turn; and the turn's start and end the same way.

On PostgreSQL each of those is one statement now (`batched.py`): data-modifying
CTEs, in which the conversation's UPDATE is the gate the rest depends on — no
row, and the lease is not the turn's — and those that stand alone run in
autocommit, with no BEGIN or COMMIT of their own. The statement that takes the
lease returns the tenant's daily budget with it. SQLite, which answers in
process, keeps its statements one at a time.

What is written is what was. The same two turns — three tool calls, an
escalation among them — write the same rows both ways: messages, events, the
ledger, the tool calls and their actions, the conversation, the escalation;
so does a turn its provider fails, its fallback reply and all. A turn whose
lease is another's writes its model call's ledger row, as before, and nothing
else: every other row a statement makes goes through the gate, so without the
lease it runs no insert, and draws no id. The 313 reference solutions leave
the world and the action log as the benchmark's own episodes do, and every
load run replayed identically.

A statement in autocommit is its own COMMIT, so a turn's end whose answer is
lost on its way back is a turn finished and not heard. It is answered 503, as
in v83, and its key settled once the database answers again — with the answer
its `turn.completed` holds, so that the retry under the key gets the turn back
rather than running it again; forgotten, as in v83, if the turn did not
finish. (The same holds one statement at a time, on SQLite too, where the
answer lost is that of the end's COMMIT.)

Measured on the same two vCPUs, 2026-11-01, v83 and v84 alternating — three
runs of each, two with the database further off (median, and the range). The
database further off is a relay of the load test's own in front of
PostgreSQL (`--db-latency-ms 1`), one thread in a process of its own: on its
own it adds 1.45–1.53 ms to a round trip from one client to sixteen, as a
database in another zone might; through a run, sampled every 0.2 s, it added
1.4 ms at one client and 1.9–3.2 ms at sixteen, where it waits for the two
cores with everything else:

| PostgreSQL, one process | v83 | v84 |
|---|---|---|
| a turn's statements, as PostgreSQL counted them | 60.7: 42.9, and 17.8 BEGIN, COMMIT, savepoints | 30.8: 21.2, and 9.6 |
| … its transactions | 8.3 | 4.2 |
| 1 client: turns a second | 20.6 (19.2–21.9) | 25.5 (22.3–25.9) |
| … the server's CPU a turn (ms) | 25.6 (24.1–26.2) | 19.2 (19.0–21.1) |
| … a turn, p50 / p95 / p99 (ms) | 46 / 58 / 63 | 37 / 48 / 58 |
| 16 clients: turns a second | 35.7 (34.6–40.0) | 41.2 (41.2–43.5) |
| … the server's CPU a turn (ms) | 24.0 (21.3–24.6) | 18.6 (17.3–18.9) |
| … a turn, p50 / p95 / p99 (ms) | 411 / 585 / 658 | 347 / 499 / 583 |
| ***The database further off*** | | |
| 1 client: turns a second | 6.7 (6.6–6.8) | 11.1 (10.8–11.3) |
| … a turn, p50 / p95 / p99 (ms) | 144 / 174 / 197 | 86 / 104 / 115 |
| … what the relay added to a round trip, each run (ms) | 1.40, 1.42 | 1.38, 1.39 |
| 16 clients: turns a second | 35.4 (34.2–36.6) | 42.1 (41.5–42.7) |
| … a turn, p50 / p95 / p99 (ms) | 414 / 586 / 696 | 341 / 496 / 576 |
| … what the relay added to a round trip, each run (ms) | 1.86, 2.01 | 2.36, 3.16 |

What it says:

1. **Half the round trips.** A turn is 30.8 statements on PostgreSQL where it
   was 60.7, in 4.2 transactions where it was 8.3: a model call's step is one
   statement where it was six, a tool call's record one where it was five,
   the turn's end one where it was four.
2. **A quarter less of the server's CPU.** Each statement costs the service
   its execution in SQLAlchemy and its round trip in the driver: a turn costs
   19.2 ms of CPU at one client where it cost 25.6, and 18.6 at sixteen where
   it cost 24.0. One process answers 24% more turns a second at one client
   and 15% more at sixteen, where its two cores are the limit.
3. **The further off the database, the more of a turn's time it saves.**
   With 1.4 ms added to each round trip, a turn at one client took 144 ms — 85 of
   them the relay's — and takes 86: 66% more turns a second. At sixteen
   clients the relay moved neither version — as many turns a second, answered
   as fast, as without it — because a turn there waits for the two cores, not
   for the database: what one statement a step saves there is the CPU (2).
   Where the database is in another rack or zone, as a managed one often is,
   and the service has cores to spare, the round trips are most of the time a
   turn spends in the service.
4. **Nothing else moved**: every request answered 200 in every run, every run
   replayed identically, and the reference solutions' worlds and action logs
   are the benchmark's.

What it does not do:

- **SQLite is as it was**: it has no data-modifying CTEs, and in process no
  round trips to save.
- **The reads are as they were.** Of a turn's 30.8 round trips, 5.5 read a
  customer's slice again after one of her writes — half of these turns write
  — and two read the conversation's history and actions as the turn starts;
  a tool call that reads still has a transaction of its own (roadmap).

### Fewer reads a turn (v85)

What was left of a v84 turn's 30.8 statements, once its writes were one
statement each, was mostly reading what the process already had and
transactions around single statements:

- **11 statements to read a customer's slice again** after one of her writes —
  one a table, half these turns: 5.5 a turn.
- **A transaction around each call that only reads** — BEGIN, her
  write_seq, its record, COMMIT, 1.6 times a turn — so that the slice and the
  record were of one state of her world.
- **The conversation read back as each turn began** — its messages and its
  actions, in a transaction of their own — when the turn before, on the same
  process, had just written them.
- **The lease in a transaction of its own**, so that a refused turn's lease
  rolled back with it.

On PostgreSQL, v85 keeps what it has and asks only what it must:

1. **A slice is one statement** (`store._slice_statement`): each of her tables
   one JSON array, in its order, and her write_seq — one snapshot, so no
   transaction is needed around it — the tables of her orders read one order
   at a time on their (tenant, order) index. It equals the slice read one
   table at a time, row for row, in the same order and of the same types. Its
   plan is the statistics' to choose, so seeding a tenant ends with ANALYZE:
   a tenant they do not count was planned as a scan of it (WHAT_FAILED #74).
2. **A call that only reads is one statement.** It runs on the slice kept for
   her, with no transaction, and its record (`batched.READ`) writes only while
   her write_seq is still the one that slice was read at. If her world has
   moved — another conversation of hers, on another process, wrote — nothing
   is written, and the call runs again on her world as it is now. A write
   forgets the slice it ran on once it commits, so the read after it reads
   her world first rather than try the old one.
3. **A conversation is kept** (`runtime.Histories`, `PASAR_HISTORY_CACHE_MB`):
   its messages and actions as its last turn on the process left them — as
   stored: the tool calls' arguments and the actions' as JSONB returns them,
   which orders an object's keys its own way and writes `1e2` as `100` — with
   the counters that turn's end returned. The next turn's lease returns the
   conversation's counters; if they are the same, nothing was written to it
   since, by any process (every write counts itself, in the statement that
   makes it), and the turn reads nothing. A turn that fails keeps nothing;
   what is kept is counted as Python holds it, least recently used out.
4. **The lease and her message stand alone**: the lease one statement, taken
   only if a turn may run — the conversation's turns, budget and tokens, and
   its tenant's day, checked in it — so a turn refused never holds it, and a
   request on it at the same time is told why; her message one, when the
   conversation was kept.

What is written is what was: the same turns write the same rows in v85 as
one statement at a time, and every run below replayed identically. And what
was kept is what the database holds. Through the whole test suite — the 313
reference solutions and 40 multi-turn episodes, on both databases, among
them — every slice and every conversation a turn used from what it kept is
compared with the database as it is, key order and value types too, and a
difference fails the turn (`store.CHECK_KEPT`).

Measured as v84 was, on the same two vCPUs, 2026-11-02, v84 and v85
alternating — three runs of each, two with the database further off (median,
and the range):

| PostgreSQL, one process | v84 | v85 |
|---|---|---|
| a turn's statements, as PostgreSQL counted them | 30.8: 21.2, and 9.6 BEGIN, COMMIT, savepoints | 14.6: 12.6, and 2.0 |
| … its transactions | 4.2 | 0.6 |
| 1 client: turns a second | 26.0 (25.2–27.9) | 29.4 (28.7–33.5) |
| … the server's CPU a turn (ms) | 19.1 (17.6–19.5) | 16.6 (14.9–16.8) |
| … a turn, p50 / p95 / p99 (ms) | 36 / 47 / 54 | 32 / 42 / 53 |
| 16 clients: turns a second | 42.7 (40.8–45.2) | 47.3 (45.3–49.4) |
| … the server's CPU a turn (ms) | 17.9 (17.2–18.4) | 14.5 (14.3–15.2) |
| … a turn, p50 / p95 / p99 (ms) | 345 / 492 / 575 | 300 / 450 / 541 |
| ***The database further off*** | | |
| 1 client: turns a second | 10.8 (10.7–10.9) | 16.1 (15.8–16.4) |
| … a turn, p50 / p95 / p99 (ms) | 88 / 107 / 121 | 57 / 76 / 90 |
| … what the relay added to a round trip, each run (ms) | 1.39, 1.46 | 1.49, 1.47 |
| 16 clients: turns a second | 38.6 (36.0–41.3) | 43.7 (43.0–44.4) |
| … a turn, p50 / p95 / p99 (ms) | 374 / 521 / 601 | 321 / 476 / 545 |
| … what the relay added to a round trip, each run (ms) | 3.04, 2.30 | 4.39, 3.26 |

What it says:

1. **Half the statements again**: 14.6 a turn where v84 sent 30.8 and v83
   60.7, and 0.6 transactions where there were 4.2 — those of the writes,
   now the only transactions a turn has.
2. **Less of the server's CPU**: 16.6 ms a turn at one client where it was
   19.1, 14.5 at sixteen where it was 17.9 — 13% more turns a second at one
   client, 11% at sixteen, where the two cores are the limit.
3. **Further off, a third less of a turn's time.** With 1.4 ms on each round
   trip, a turn at one client took 88 ms — 44 of them the relay's — and takes
   57; one client gets 49% more turns a second. At sixteen clients, where a
   turn waits for the cores more than for the database, 13% more — through a
   relay that added more to v85's round trips than to v84's.
4. **Nothing else moved**: every request answered 200, and every run replayed
   identically. Measured after the review's fixes: before them, the same
   comparison gave 20% and 6% more turns a second at one client and sixteen,
   and 50% further off — the same story, run to run.

What it does not do:

- **Another process's turn is read again.** The conversation's counters have
  moved, and the next turn on this process reads it whole, as v84 did every
  turn; a read on a slice from before another process's write costs one
  statement to find that out.
- **The writes are as they were**: BEGIN, her lock, an id, a savepoint, the
  rows, the record, COMMIT — ten statements a write, now a third of a turn's
  (roadmap).
- **SQLite is as it was**, in process, with no round trips to save.
- **What it keeps is memory**: up to `PASAR_HISTORY_CACHE_MB` (64) of
  conversations a process, the least recently used out first.

### One statement a write (v86)

After v85, a tool call that changed the customer's world was the one thing in
a turn that still had a transaction: BEGIN, her lock, an id from the
sequence, a savepoint, her write_seq, the rows, the outbox, its release, the
record, COMMIT — 9.5 statements a write as PostgreSQL counted them, 4.75 a
turn in this workload, where half the turns write; and the read after it
read her slice again, because a write forgot the slice it ran on — 0.5
more.

On PostgreSQL, v86 writes a call as it reads one:

1. **The tool runs with no transaction**, on the slice kept for her or one
   read in one statement, as a read's has since v85.
2. **Its ids are drawn while her world is that one** (`store._Q_NEXTVAL_IF`):
   the tenant's next value only if her write_seq is still the slice's — else
   none, and the call runs again on her world as it is, rather than leave an
   id unused. The ids a try drew and did not keep go to its next try.
3. **Its change and its record are one statement** (`batched.WRITE`), in
   autocommit: her row locked first, and only if her write_seq is still the
   one the call ran on and the lease still the turn's, her next write, the
   rows the call changed — each only if still the version read — the rows it
   made, the outbox's tickets, and the record. Else nothing, and it says
   which: the lease gone ends the turn (409), her world moved runs the call
   again. A row not the version read — which her write_seq says cannot be,
   but for a writer that does not advance it — ends the statement in an
   error, so that none of it is written: a statement is all or nothing, where
   a transaction's version check rolled the rest back.
4. **The slice it leaves is kept** (`store._left`): her slice with what the
   call changed, as the database will read it back, at her next write_seq — so
   the call after it reads nothing of her world.
5. **A change the store refuses** — a rule of its own no guard of the
   platform's foresaw — refuses the whole statement, and the call runs again
   in the transaction, where the savepoint records it as refused, with the
   id the statement drew: the savepoint is the rare path. So does a change to
   a table, a field or a key the statement does not write.
6. **A customer whose writes keep losing** — a write that lost to another of
   hers on a world it had just read — has her writes sent to the transaction
   for a second (`store.CONTENDED_SECONDS`), where they wait for her lock
   rather than run on a world bound to move.

What is written is what was. The same turns write the same rows one statement
a write as one statement at a time — the escalation, its ticket and the
customer's row compared now too — and the 313 reference solutions leave the
world and the action log as the benchmark's episodes do. And what was kept
is what the database holds: every slice a write left that a call then used is
compared with the database as it is, through the whole suite
(`store.CHECK_KEPT`).

Measured on another machine than v85 was: an Apple M5 (4 performance and 6
efficiency cores, macOS 27), PostgreSQL 16.15 on the same machine, its
desktop session running; so v85 was measured again beside it, 2026-12-03,
alternating — three runs of each, two with the database further off, two
with every client on one customer, 2,000 turns a run (median, and the range).
The server is one process, as before; the relay that puts the database 1 ms
further off (`--db-latency-ms 1`) added 1.2 ms to a round trip at one client
here, and 1.0 at sixteen:

| PostgreSQL, one process | v85 | v86 |
|---|---|---|
| a turn's statements, as PostgreSQL counted them | 14.6: 12.5, and 2.1 BEGIN, COMMIT, savepoints | 10.7: 10.3, and 0.4 |
| … its transactions | 0.7 | 0.2 |
| 1 client: turns a second | 172.8 (170.2–174.1) | 195.7 (194.7–198.2) |
| … the server's CPU a turn (ms) | 2.7 (2.6–2.7) | 2.4 (2.3–2.4) |
| … a turn, p50 / p95 / p99 (ms) | 5.4 / 6.7 / 7.6 | 4.7 / 6.5 / 7.2 |
| 16 clients: turns a second | 376.2 (367.4–383.6) | 391.6 (388.2–398.2) |
| … the server's CPU a turn (ms) | 3.5 (3.5–3.6) | 3.2 (3.2–3.3) |
| … a turn, p50 / p95 / p99 (ms) | 39.1 / 53.9 / 63.7 | 37.4 / 50.5 / 61.4 |
| … the database's own time a turn, executing and planning (ms)¹ | 1.39 (1.32–1.45) | 1.45 (1.38–1.60) |
| ***The database further off*** | | |
| 1 client: turns a second | 28.4 (28.3–28.4) | 34.7 (34.7–34.7) |
| … a turn, p50 / p95 / p99 (ms) | 33.4 / 47.5 / 54.1 | 25.1 / 37.8 / 44.4 |
| … what the relay added to a round trip, each run (ms) | 1.23, 1.22 | 1.23, 1.19 |
| 16 clients: turns a second | 408.9 (406.5–411.4) | 440.4 (438.3–442.4) |
| … a turn, p50 / p95 / p99 (ms) | 36.8 / 50.1 / 59.8 | 32.8 / 41.6 / 52.9 |
| … what the relay added to a round trip, each run (ms) | 1.02, 1.05 | 1.03, 1.04 |
| ***Every client on one customer*** (`--hot`, 16) | | |
| turns a second | 263.8 (246.1–281.4) | 279.8 (278.8–280.7) |
| … a turn's statements | 15.7 | 15.8 |
| … a turn, p50 / p95 / p99 (ms) | 28.1 / 149.7 / 197.9 | 29.1 / 143.4 / 173.4 |
| … calls run again, each run | 547, 560 | 598, 655 |

¹ `pg_stat_statements` with `track_planning` on, for the turns alone: three
more runs of each at 16 clients. Time inside the server, lock waits among it,
not its CPU alone.

What it says:

1. **A write is two statements, and no transaction.** Where a write was 9.5
   statements in a transaction and the read after it one more, it is its id
   and the statement that writes it: a turn of this workload is 10.7 round
   trips where it was 14.6 (and 30.8 in v84, 60.7 in v83), in 0.2
   transactions where it was 0.7 — those of opening a conversation and of
   reading one back, none of a tool call's.
2. **Less of the server's CPU**: 2.4 ms a turn at one client where it was
   2.7, 3.2 at sixteen where it was 3.5 — 13% more turns a second at one
   client, 4% at sixteen, where one process is the limit.
3. **Further off, a quarter less of a turn's time.** With 1.2 ms on each
   round trip, a turn at one client took 33.4 ms and takes 25.1; one client
   gets 22% more turns a second, sixteen 8%.
4. **The database works a little more a turn**: 1.45 ms where it was 1.39.
   It plans fewer statements a turn — 9.3 where it planned 11.0 — but the one
   that writes, every time it runs (500 of 500 times in a run, 0.37 ms each
   where it executes in 0.25): PostgreSQL keeps custom plans for it.
5. **On one customer, as v85.** Every client writing for one customer, its
   writes lose to each other: the first that loses on a world it had just
   read sends hers to the transaction for a second, which waits for her lock
   as v85's did — as many turns a second, as many statements, within the
   runs' range. Before that, the review measured it worse than v85: every
   write run three times (WHAT_FAILED #75).
6. **Nothing else moved**: every request answered 200 and every run replayed
   identically. And a deadlock v85 has is gone: with every worker on one
   customer, two server processes and a conversation opened every turn, v85
   deadlocked 3 times in 3 runs — 2 conversations opened answered 500 — and
   v86 none in 3, its customer's lock no longer one her foreign keys wait for.

At sixteen clients both versions answered more turns a second through the
relay than without it, on this machine; why is not known. The comparison is
of the two versions, run by turns, under the same conditions.

What it does not do:

- **A write still draws its ids one statement each**, before the statement
  that writes it: 0.5 of a turn's 10.7 here. The tool asks for an id as it
  runs, and the benchmark's names are the tenant's next numbers.
- **Ids skip where a call does not keep them** — a try that loses to another
  write of hers after drawing, or a call that then fails or writes nothing —
  as a transaction rolled back always left them; the contended customer's
  writes, in the transaction, draw under her lock.
- **The guard's error draws an event id** it does not use, as any statement
  rolled back does. It fires only for a writer that changes her rows without
  advancing her write_seq, which a deployment with one runs with
  `PASAR_SLICE_CACHE=0`.
- **The statement is planned each time it runs** (above, 4): its generic
  plan is as good — key lookups, the test checks both — but PostgreSQL does
  not choose it.
- **SQLite is as it was**: one writer, in process, no round trips to save.

### Tokens streamed from the provider (v87)

Through v86 a turn asked for as a stream sent each step as it was written: the
model's reply reached the customer with its step's `model.call`, once the
provider had said all of it. The backends asked for whole answers.

v87 asks the provider to stream for a turn whose client is reading a stream,
and only for one:

1. **The request is the backend's own**, with `"stream": true` added (and, for
   chat completions, `stream_options` asking for the usage at the end). A turn
   not asked for as a stream sends the request it sent before, byte for byte.
   OpenAI's chat completions and Anthropic's messages stream; the Responses
   API does not.
2. **The stream is read as Server-Sent Events are** (`models._Events`): from its
   bytes, lines ending at CR, LF or CRLF and nowhere else — JSON may hold
   U+2028 raw, and a reader that splits as `str.splitlines` does would cut a
   line there (WHAT_FAILED #76).
3. **It is put back together as the whole answer was** (`_ChatStream`,
   `_MessagesStream`) and handed to the backend's own `parse()`: the same
   message, tool calls and usage as the whole answer gives, so what is stored,
   charged and replayed does not depend on how it came. It is an answer only
   once it says why it stopped; a stream that ends before that is a dropped
   connection, retried. An error the provider sends inside it is the refusal
   the same error would have been as a status, retried alike.
4. **Each piece of text is a `model.delta` frame**, the first of an attempt at
   once and what follows run together into one at most every 50 ms
   (`app.DELTA_SECONDS`). No row holds it, so it has no id. An attempt that
   fails after saying some is withdrawn — `model.retracted`, with how many
   characters — before the gate tries again: a client keeps a step's text from
   the attempt its `model.call` ends. That `model.call` says it was streamed,
   when its first text came (`first_token_ms`, and the histogram
   `pasar_model_first_token_seconds`) and what was withdrawn: no statement
   more.

Measured on the same machine as v86 — an Apple M5, PostgreSQL 16.15, its
desktop session running — 2026-12-04, v86 and v87 alternating. The streamed
turns ran on the load test's stand-in provider (`--stream --provider`): the
mock agent's answers, as OpenAI's chat completions, the first piece after
300 ms and one every 20 ms after it — a turn's three steps take 1.6 s — so
that what differs is how the reply comes, not the model. Three runs each (100
turns at one client, 400 at sixteen), two with the database 1 ms further off
(60 and 300 turns; the relay added 1.4–1.6 ms a round trip); median, and the
range:

| PostgreSQL, one process | v86 | v87 |
|---|---|---|
| ***A stream's turns, on the stand-in provider*** | | |
| 1 client: the reply's first text, p50 / p95 / p99 (ms) | 1631 / 2104 / 2114 | 1011 / 1365 / 1380 |
| … the turn, p50 / p95 / p99 (ms) | 1632 / 2105 / 2116 | 1632 / 2105 / 2113 |
| … the server's CPU a turn (ms) | 24.1 (24.1–24.6) | 39.1 (38.5–39.6) |
| 16 clients: the reply's first text, p50 / p95 / p99 (ms) | 1609 / 2092 / 2183 | 1000 / 1349 / 1494 |
| … the turn, p50 / p95 / p99 (ms) | 1611 / 2094 / 2183 | 1607 / 2087 / 2205 |
| … turns a second | 9.5 (9.5–9.6) | 9.5 (9.5–9.6) |
| … the server's CPU a turn (ms) | 12.7 (11.7–13.2) | 16.4 (14.6–16.6) |
| further off, 1 client: first text p50 / turn p50 (ms) | 1646 / 1648 | 1028 / 1649 |
| further off, 16 clients: first text p50 / turn p50 (ms) | 1630 / 1633 | 1019 / 1629 |
| … the server's CPU a turn, 1 and 16 clients (ms) | 28.0, 15.2 | 43.7, 20.8 |
| a turn's statements, 1 and 16 clients | 13.1, 11.3 | 13.1, 11.2 |
| ***Turns not streamed*** | | |
| the stand-in, 16 clients: turns a second | 9.5 (9.5–9.5) | 9.5 (9.5–9.6) |
| … the server's CPU a turn (ms) | 12.3 (12.3–12.3) | 12.2 (12.1–12.4) |
| … the turn, p50 / p95 / p99 (ms) | 1613 / 2096 / 2198 | 1614 / 2094 / 2181 |
| the mock, 1 client (2,000 turns): turns a second | 198.9 (197.2–199.5) | 198.6 (198.4–198.8) |
| … the server's CPU a turn (ms) | 2.3 (2.2–2.3) | 2.3 (2.3–2.3) |
| the mock, 16 clients: turns a second | 391.2 (387.9–399.8) | 387.3 (386.5–397.8) |
| … the server's CPU a turn (ms) | 3.2 (3.2–3.3) | 3.2 (3.2–3.3) |
| … a turn's statements | 10.8 | 10.8 |
| ***64 clients, a piece every 5 ms*** (two runs of 3,840 turns) | | |
| turns a second | 115.2 (113.9–116.6) | 69.4 (66.2–72.6) |
| the reply's first text, p50 / p95 / p99 (ms) | 488 / 919 / 1481 | 550 / 1623 / 2072 |
| the turn, p50 / p95 / p99 (ms) | 489 / 927 / 1481 | 722 / 1812 / 2263 |
| the server's CPU a turn (ms) | 5.2 (5.1–5.2) | 9.9 (9.5–10.3) |

The first text of v86 is its reply's `model.call`, at the end of the turn; the
load test reads either (`--stream`).

What it says:

1. **The customer reads the reply 0.6 s sooner, the turn ending when it did.**
   At the median, its first text came at 1.01 s where it came at 1.63, at one
   client and at sixteen, and with the database further off — 0.62 s before
   the turn's end, the time the stand-in takes to say its reply, which the
   customer no longer waits for. The turn takes as long as it did: what is
   stored waits for the whole answer, as before.
2. **Each piece costs the server CPU**: 15.0 ms a turn more at one client
   (39.1 where it was 24.1) and 3.7 more at sixteen (16.4 where it was 12.7):
   the pieces read from the provider, and the frames sent. At sixteen clients
   both versions answered as many turns a second: the stand-in's 1.6 s was
   the limit, not the process.
3. **At 64 clients and a piece every 5 ms, one process cannot read the
   streams in time**: 69 turns a second where v86 answered 115, a turn at the
   median in 722 ms where it took 489, its CPU 9.9 ms where it was 5.2 — and
   the first text came no sooner at the median (550 ms, the two runs 397 and
   702, against 488), later at the tail. The review measured 27–30 µs of CPU
   a piece in httpx's read path alone (a whole answer is one read). That
   stand-in sends 200 pieces a second a stream; a deployment streaming at
   that rate needs more processes (`PASAR_WORKERS`) than one that does not.
4. **A turn not asked for as a stream is as it was**: the same request to the
   provider (a test compares them), the same CPU, throughput and latency
   within the runs' range, on the mock and through the stand-in.
5. **Nothing more to the database**: the same statements a turn in every
   configuration; what a streamed step records is in its `model.call`.
6. **Every request answered 200 and every run replayed identically.**

What it does not do:

- **OpenAI's Responses API is not streamed**: its turns come step by step as
  before.
- **The text said is not kept until its step's `model.call`**: a client that
  drops the stream and reads `GET .../events?after=` gets the step, not its
  pieces; and a stream shows the pieces of the process that runs the turn
  only — there is no stream of them between processes.
- **The reads are not paced**: every piece the provider sends is read as it
  comes, whoever is reading the stream (above, 3). Reading a fast stream once
  every frame interval, or streaming only so many calls at once, would read
  fewer times; neither is built.
- **What an attempt said before it failed is not charged**: the ledger charges
  the calls that answered. The provider may bill the attempt.
- **A lease lost mid-answer does not stop the provider's stream**: the call
  runs to its end, its text is sent, and the turn ends 409 with nothing more
  written.
- **A chat stream that never says why it stopped is never an answer**: a
  provider that sends no `finish_reason` would have every streamed call retried
  and failed. Read after its last event: 0.25 s at most
  (`models.DRAIN_SECONDS`), so that a connection is kept for the next call.
- **httpcore tries to import `sniffio` on every lock it makes** — four to seven
  times a provider call, 9–22 µs each, here and in v86 alike, for a module
  that is not installed (the review measured it). It is not changed here.

### A customer's own token (v88)

Through v87 every request came with the tenant's API key — the storefront's
backend's, which reaches every one of its customers' conversations. The
backend said which customer a conversation was for (`user_id`), and the
service took its word: a customer's own client could not talk to the service
without that key, and a client that had it could act for any customer.

v88 gives a customer a token of her own (`tokens.py`):

1. **Her storefront signs it**, for a customer it has signed in: a JWT, HS256,
   naming her (`sub`), the service (`aud: "pasarbench"`), when it ends (`exp`,
   at most `PASAR_TOKEN_MAX_SECONDS` ahead: an hour) and the key it was signed
   with (`kid`). Any JWT library signs one. The service takes HS256 and no
   other algorithm, and checks the type and bounds of every claim it reads: a
   time that is not a number or is before the epoch, a `sub` with a control
   character or longer than a `user_id`, a part of the token spelled two ways,
   a signature cut short — each refused.
2. **The service keeps no key that signs.** A token key is shown once, when it
   is made (`create-token-key`, or the admin API). The service derives it
   again when a token comes, from the deployment's `PASAR_TOKEN_SECRET` (in
   the environment, the same on every process) and the key's row: its id, its
   tenant and a salt. A copy of the database signs nothing, nor does the
   secret without the rows; a row moved to another tenant derives another
   key. Revoked, a key's tokens are refused within 30 s on every process, as
   an API key's requests are.
3. **It reaches her conversations alone.** She opens conversations for herself
   and no one else, on the model and in the market her storefront signed for
   (the default model and her own country if it named none; the body may
   repeat them, not choose others — what she is served, and what it costs, is
   the storefront's to say). Another customer's conversation answers 404, as
   another tenant's does — read, posted to, streamed, closed, listed or paged
   past — and the condition is in the statements those requests run anyway:
   a turn on her token runs as many statements as one on the key. Her list is
   read by an index of a customer's conversations (migration 0004), not a scan
   of her tenant's. The tenant's ledger, the audit log (which holds the
   tenant's own count of writes) and the system prompt stay the storefront's:
   403. A failed provider's own words — they name its endpoint, and can quote
   what it was sent — and where her model is served from (`base_url`,
   `extra_body`) are not shown her: a turn that failed says so in a fixed
   sentence, in its answer, its stream, its events and its replay.
4. **Her Idempotency-Keys are hers**: kept under her id, so that two customers
   who send the same key, or a customer and her storefront, never meet. The
   storefront's keys are as they were, but for one that begins as a
   customer's is kept (`\x1e`): 400.
5. **Refused, it says why**: 401 `invalid-token` with a `reason` a client can
   branch on — `expired` is a token to sign again — counted by reason
   (`pasar_customer_tokens_refused_total`). Her requests are logged with her
   key's id and her own (`key_id`, `user_id`), never the token.
6. **A browser may call it**: `PASAR_CORS_ORIGINS` names the storefront's
   origins (no `*`, no cookies; `Retry-After` and `X-Request-ID` readable).
   Off unless set.

Measured on the same machine as v87 — an Apple M5, PostgreSQL 16.15 —
2026-12-04, on the mock model: v87 and v88 alternating, each on the
storefront's API key; then v88's turns on the key beside the same turns on
each customer's own token (`--customer-tokens`). Every run began on an empty
database (v87's migrations do not know 0004). Three runs each of 2,000
turns at one client and at sixteen, two with the database 1 ms further off
(600 and 2,000 turns; the relay added 1.0–1.4 ms a round trip); median, and
the range:

| PostgreSQL, one process | v87 | v88 |
|---|---|---|
| 1 client: turns a second | 203.5 (203.4–206.0) | 203.5 (200.6–205.5) |
| … the server's CPU a turn (ms) | 2.3 (2.2–2.3) | 2.3 (2.2–2.3) |
| … a turn, p50 / p95 / p99 (ms) | 4.5 / 6.2 / 6.8 | 4.5 / 6.2 / 6.9 |
| 16 clients: turns a second | 413.6 (400.6–416.0) | 414.0 (351.9–415.8) |
| … the server's CPU a turn (ms) | 3.2 (3.1–3.3) | 3.2 (3.1–3.5) |
| … a turn, p50 / p95 / p99 (ms) | 35.4 / 45.9 / 58.1 | 35.4 / 45.9 / 54.0 |
| further off, 1 client: turns a second | 32.6 (32.3–33.0) | 33.2 (32.9–33.6) |
| … the server's CPU a turn (ms) | 6.8 (6.7–6.9) | 6.5 (6.2–6.7) |
| … a turn, p50 / p95 / p99 (ms) | 26.6 / 39.4 / 46.5 | 25.5 / 39.6 / 45.3 |
| further off, 16 clients: turns a second | 441.4 (437.0–445.7) | 443.7 (441.4–446.0) |
| … the server's CPU a turn (ms) | 2.95 (2.90–3.00) | 2.85 (2.80–2.90) |
| … a turn, p50 / p95 / p99 (ms) | 32.5 / 41.6 / 50.7 | 32.6 / 41.0 / 53.0 |
| a turn's statements, 1 and 16 clients (further off) | 10.7, 10.8 (11.1, 10.8) | 10.7, 10.8 (11.1, 10.8) |

| v88, PostgreSQL, one process | the storefront's key | her own token |
|---|---|---|
| 1 client: turns a second | 201.9 (201.2–203.9) | 199.9 (199.7–200.3) |
| … the server's CPU a turn (ms) | 2.3 (2.3–2.3) | 2.3 (2.3–2.3) |
| … a turn, p50 / p95 / p99 (ms) | 4.6 / 6.3 / 6.8 | 4.6 / 6.3 / 6.9 |
| 16 clients: turns a second | 415.8 (415.0–429.8) | 415.3 (412.3–415.8) |
| … the server's CPU a turn (ms) | 3.2 (3.1–3.2) | 3.1 (3.1–3.2) |
| … a turn, p50 / p95 / p99 (ms) | 35.3 / 45.0 / 54.3 | 35.3 / 45.3 / 54.7 |
| a turn's statements, 1 and 16 clients | 10.7, 10.8 | 10.7, 10.8 |

What it says:

1. **A storefront's turns are as they were**: on its API key, v88's turns
   ran within v87's range in every configuration — turns a second, the
   server's CPU, the latency — in the same statements a turn. (One of v88's
   runs at sixteen clients did 352 turns a second, the other two 414 and
   416.)
2. **Her token costs no statement**: her turns ran 10.7 and 10.8 statements,
   as the key's did. The condition that keeps her to her conversations is in
   statements the request runs anyway, and her key's row is read once in
   30 s on a process, as an API key's is.
3. **And next to no CPU**: a token is verified in 6 µs with its key cached —
   the HMAC, two base64 parts, two JSON objects. At one client her turns ran
   1% fewer a second than the key's beside them (199.9 against 201.9),
   within the range of the key's runs beside v87 (200.6–206.0); the
   server's CPU a turn was the same to the tenth of a millisecond.
4. **Every request answered 200 and every run replayed identically.**

What it does not do:

- **It does not tell the agent who she is.** The agent still asks for her
  digits where the policy says to: the policy is the benchmark's, and the
  service runs it unchanged. The token decides who may talk to the service
  for her, not what the agent believes.
- **Her client sees most of her conversation as the storefront's backend
  does**: its costs, its model's name and provider, every tool call the agent
  made and what each was told, in the events and the turn's answer. A
  storefront that would keep more from her keeps its customers behind its
  backend.
- **Her requests count against her storefront's rate and budgets**: one
  customer can spend the tenant's requests a second, or open conversation
  after conversation until the day's budget is spent. There is no limit a
  customer (v90 gives her [her own](#a-customers-own-limits-v90)).
- **A token is good until it ends**, an hour at most: there is no revoking one
  token, only its key and every token signed with it.
- **The key is shared**: the storefront signs with a key the service can
  derive again. Keys of which the service would keep only the public half
  (Ed25519, ES256) need a cryptographic library the service does not have
  (`cryptography`); it was not added. Changing `PASAR_TOKEN_SECRET` refuses
  every tenant's tokens at once.
- **A token that names a key there is not costs a lookup** — once in 30 s for
  each key id, on each process — as an unknown API key costs one each time:
  requests are limited once they are a tenant's, not before.
- **CORS is the deployment's**, not a tenant's; and an answer 500 carries no
  CORS header (Starlette answers it outside the middleware), so that a browser
  on another origin sees a network error.
- **An API key's request with `"user_id": null`** is told the field is
  required (422), where v87 said it should be a string.

### Retention and erasure (v89)

Through v88 a conversation was kept for as long as the database was: every
message a customer typed, every reply, every argument the agent gave a tool —
an address she changed to, the reason she gave for a return — and the answers
kept for retries, which repeat them. Nothing removed any of it, and no
customer could ask for it to go.

v89 erases what was said and keeps what was done (`erasure.py`):

1. **Erasing a conversation** closes it and removes its text in one
   transaction: its messages (the system prompt's too — its digest stays on
   the conversation), its events (one `conversation.erased {why}` is left,
   written before the others go, so that a reader picking up with `?after=`
   is told), its tool calls' and actions' arguments and errors, the rows a
   write changed, the calls' ids and a tool's name the model made up
   (`unknown`), and the answers kept under its messages' Idempotency-Keys.
   What stays is ids, numbers and outcomes: the conversation's row, its
   turns, usage and cost; each tool call's tool, whether it ran and was
   allowed, the writes it read and made and the ids it drew; and the
   ledger's rows — what the tenant was charged does not change when a
   customer is erased.
2. **The storefront asks**, with its API key: `POST /v1/conversations/{id}/erase`,
   or `POST /v1/customers/{user_id}/erase` for every conversation of hers —
   all or none (66,000 conversations of a message each in 2.0 s). A customer's own
   token is refused (403): the record of what the agent did for her is the
   storefront's to keep or erase, not her client's. The CLI does the same
   (`erase-conversation`, `erase-customer`).
3. **A turn is never erased under.** A conversation a turn holds answers 409
   (try again after it); one whose lease has expired — its process stopped —
   is erased, and its lease cleared in the statement that checks: a turn that
   asks for it after is refused (closed), and a turn still running somewhere
   finds its lease gone at its next write and writes nothing more.
4. **A kept answer cannot come back.** A message's key now names its
   conversation (migration 0005, which tags those kept before it too): the
   erasure deletes it, and an answer being kept as the erasure runs meets it
   on the key's row — kept first, it is deleted; kept after, it finds the row
   gone and the conversation erased (read `FOR SHARE`, which waits for an
   erasure under way), and keeps nothing. The erasing process keeps the
   conversation out of its history cache, even from a turn that ended just
   before.
5. **Retention**: a tenant's period (`PUT /v1/retention`, `retention_days`
   when it is made, or the CLI's `retention`; otherwise the deployment's
   `PASAR_RETENTION_DAYS`; unset, kept until erased) erases a conversation
   that many days after its last turn or its closing. Each process sweeps for
   them every `PASAR_RETENTION_SWEEP_SECONDS` (an hour; 0: the operator's
   `gc` does), fifty a transaction, oldest first, through an index of the
   conversations not yet erased — an erased one leaves it, so a sweep never
   walks the years it has already erased — and passes over one a turn holds,
   for the next sweep. Two processes sweeping at once erase each
   conversation once; a batch that deadlocks with a customer's erasure is run
   again.
6. **Replay says what it can no longer run.** A customer one of whose writes
   was erased has no arguments left to rebuild her world with: replay leaves
   her out — none of her calls run, her rows compared on neither side — and
   runs everyone else's; an erased read is not run, and leaves no one out.
   The report counts both (`erased`).

Measured on the same machine as v88 — an Apple M5, PostgreSQL 16.15 —
2026-12-05, on the mock model: v88 and v89 alternating, every run from an
empty database. Three runs each of 2,000 turns at one client and at sixteen,
two with the database 1 ms further off (600 and 2,000 turns; the relay added
0.99–1.20 ms a round trip), and three each with an Idempotency-Key on every
turn (`--keys`, new in v89's load test: what 0005 adds to a turn, a key's
conversation and its index entry); median, and the range:

| PostgreSQL, one process | v88 | v89 |
|---|---|---|
| 1 client: turns a second | 198.5 (196.3–200.5) | 196.7 (195.7–203.8) |
| … the server's CPU a turn (ms) | 2.4 (2.3–2.4) | 2.4 (2.3–2.4) |
| … a turn, p50 / p95 / p99 (ms) | 4.6 / 6.4 / 7.0 | 4.6 / 6.5 / 7.5 |
| 16 clients: turns a second | 395.1 (376.6–407.9) | 401.4 (389.5–402.9) |
| … the server's CPU a turn (ms) | 3.3 (3.2–3.3) | 3.2 (3.2–3.3) |
| … a turn, p50 / p95 / p99 (ms) | 36.9 / 48.3 / 59.4 | 36.4 / 48.0 / 56.0 |
| further off, 1 client: turns a second | 33.8 (33.6–33.9) | 33.8 (33.7–33.9) |
| … the server's CPU a turn (ms) | 7.75 (7.70–7.80) | 7.65 (7.50–7.80) |
| … a turn, p50 / p95 / p99 (ms) | 25.6 / 39.1 / 45.5 | 25.6 / 39.0 / 47.0 |
| further off, 16 clients: turns a second | 413.9 (411.5–416.2) | 418.9 (410.0–427.7) |
| … the server's CPU a turn (ms) | 3.00 (3.00–3.00) | 2.95 (2.90–3.00) |
| … a turn, p50 / p95 / p99 (ms) | 34.8 / 44.3 / 57.8 | 34.5 / 44.0 / 56.3 |
| a key each turn, 1 client: turns a second | 166.8 (166.0–167.1) | 166.2 (162.7–168.9) |
| … the server's CPU a turn (ms) | 2.8 (2.8–2.8) | 2.8 (2.8–2.8) |
| … a turn, p50 / p95 / p99 (ms) | 5.6 / 7.6 / 8.3 | 5.6 / 7.6 / 8.2 |
| a key each turn, 16 clients: turns a second | 307.7 (305.7–308.2) | 302.8 (286.6–306.6) |
| … the server's CPU a turn (ms) | 4.4 (4.3–4.4) | 4.4 (4.3–4.7) |
| … a turn, p50 / p95 / p99 (ms) | 48.5 / 60.7 / 68.3 | 49.6 / 61.8 / 69.4 |
| a turn's statements, 1 and 16 clients (further off; a key each turn) | 10.7, 10.8 (11.1, 10.8; 17.7, 17.8) | 10.7, 10.8 (11.1, 10.8; 17.7, 17.8) |
| conversations' updates that were HOT, 1 and 16 clients (further off) | 100.0%, 99.3% (94.5%, 88.4%) | 100.0%, 99.4% (94.5%, 88.5%) |

The sweep, on a backlog: 6,000 turns' conversations made by the load test
and aged sixty days, with 20,100 conversations, 1,260,220 messages,
1,460,220 events, 420,060 tool calls and actions, and 200,000 kept answers
— a tenant's first sweep after a 30-day period is set, every run from the
same copy of it:

| a sweep alone, 3 runs | |
|---|---|
| conversations erased a second | 1,126 (1,097–1,373) |

| turns beside a process's own sweeper, alternating with none | 1 client (2 runs each) | 16 clients (5 rounds) |
|---|---|---|
| turns a second, without a sweep | 192.1 (187.6–196.5) | 283.1 (205.1–361.6) |
| … with one under way | 128.8 (121.0–136.7) | 230.7 (197.5–325.2) |
| the server's CPU a turn, the sweeper's own in it, without → with (ms) | 2.4 → 3.1 | 4.4 → 4.8 |
| a turn's p50 / p99, without (ms) | 4.8 / 7.5 | 52.1 / 94.9 |
| … with (ms) | 6.1 / 16.2 | 57.7 / 109.3 |

After it, the backlog's tables held no message and no kept answer, one
event a conversation (its `conversation.erased`), and every tool call and
action row, without their arguments. At 16 clients the machine was not quiet
— it was in use — and the runs vary more from round to round than with a
sweep or without. Of seven alternating rounds, two are left out: in them
other work took 80–86 ms of CPU a turn beside the run without a sweep (the
load test's `rest`; 6.6–12.8 in the five kept). In the five, turns beside a
sweep ran 1.2–28.8% slower than their round's without (median 7.5%), the
sweep had erased 11,650–20,100 of the 20,100 by the run's end, and in one a
turn's p99 was 944.7 ms, where its round without had 132.0.

What it says:

- **A turn costs what it did.** Nothing a turn runs is new but the key's
  conversation, written in the INSERT it was: the same statements a turn
  (10.7 and 10.8; 17.7 and 17.8 with a key each turn), the same CPU within
  the runs' ranges, and as many of the conversations' updates HOT — the
  index 0005 adds is on columns a turn does not change (`tenant_id`,
  `created_at`; the row leaves it when `erased_at` is set, which a turn
  does not do). The keys' completing UPDATE stays HOT as it was (87.3% and
  59.9% of them, v88 88.7% and 58.6%): it does not change the column the
  new index holds.
- **A sweep costs turns while it runs, and it is not paced.** Alone, one
  process erased 1,097–1,373 conversations a second — on average 63
  messages, 73 events, 21 tool calls and as many actions, and 10 kept
  answers each. Beside one client's turns, on a machine that is the
  database's too, it took a third of their rate and doubled their p99 while
  it ran; beside sixteen clients', a median 7.5% of their rate, on a machine
  in use. In a deployment's steady state a sweep erases an hour's
  conversations an hour; the first after a period is set erases the
  tenant's backlog, batch after batch until it is done.
- **A customer's erasure is one transaction**: 66,000 conversations of a
  message each took 2.0 s (two runs); one of 60,000 with 1.2 million
  messages, in the review, was more than a request is given (below).

What it does not do:

- **The commerce world is not erased**: her customer row (name, email,
  phone), her orders and their addresses, and the reasons and messages tools
  wrote there — a refund's reason, a message to a seller — which the outbox's
  tickets copy. They are the storefront's records of what was done, which the
  tools read and replay compares; erasing them is a change to her world, not
  to a conversation. v91 erases them with the customer
  ([below](#erasing-a-customers-world-v91)).
- **Replay thins with retention**: a customer drops out of it once a
  conversation of hers with a write is erased — with a period, in time, most
  of a tenant's customers. Replaying the rest from where an erased one left
  her world needs that world kept, which it is not (v91 keeps it, and starts
  her from it: [below](#erasing-a-customers-world-v91)).
- **What a provider was sent is the provider's**, and another process's
  history cache keeps an erased conversation's messages until they are
  evicted (`PASAR_HISTORY_CACHE_MB`) or it restarts — never shown, as the
  conversation is closed.
- **A rolling upgrade has a window**: the answers a v88 process keeps after
  0005 has run name no conversation, and an erasure does not reach them.
  They go when they expire and `gc` forgets them. Expired keys of every kind
  are `gc`'s to forget, as before: a sweep does not (an hourly look on every
  process through a table no index orders by expiry).
- **Erased from the tables, not at once from the disk**: PostgreSQL keeps a
  deleted row's bytes in the file at least until it vacuums the table — which,
  compacting the page, may write over them, or leave them until a row takes
  their place — and its WAL, a replica and a backup keep what they hold for
  as long as they are kept. SQLite overwrites them as it deletes
  (`secure_delete`, set on every connection), but its write-ahead log keeps
  the pages it held until a checkpoint resets the log and later writes take
  their place (`PRAGMA wal_checkpoint(TRUNCATE)` empties it at once; the
  review found her words in it after 30 more turns).
- **A sweep is not paced** (above): the first after a period is set, on a
  tenant with months of conversations, runs batch after batch beside its
  turns. Set the period when turns are few, or sweep with `gc` when it suits
  (`PASAR_RETENTION_SWEEP_SECONDS=0`).
- **A request erases what one transaction can in `PASAR_DB_TIMEOUT`**: a
  customer of 60,000 conversations and 1.2 million messages was past it in
  the review — 503 after 10 s, nothing erased, and for a second after, the
  process refused others' requests, as it does when the database does not
  answer. The CLI's `erase-customer` has no bound. v91 closes hers in one
  short transaction and erases their text a batch at a time, each bounded
  ([below](#erasing-a-customers-world-v91)).
- **Each tool call's result digest stays** (16 hex digits of a SHA-256): it is
  what replay compared, and a guess at a short result could be checked
  against it — v91's review recovered a card's last four digits from one
  in 0.1 s, and v91 erases it ([below](#erasing-a-customers-world-v91)). So
  does the ledger's `served_model`, the model's name as its provider
  reported it.
- **The deployment's period is a default, not a cap**: a tenant may set a
  longer one, up to ten years. Each process reads `PASAR_RETENTION_DAYS` from
  its own environment — set it the same on all.
- **A customer's own token cannot erase**, nor read or set the period.

### A customer's own limits (v90)

Through v89 a customer's own token (v88) counted against her storefront's
limits alone: its requests a second, shared by every customer of the
storefront and by the storefront's own backend. One customer, from her own
browser — a script, a stuck retry loop, a tab left polling — could spend
the requests of all the others and of the storefront itself, and run turn
after turn in as many conversations as she opened.

v90 gives her limits of her own, on her token alone (`limits.py`); the
storefront's API key is held to none of them:

1. **Her requests**: `PASAR_CUSTOMER_RATE` a second, `PASAR_CUSTOMER_BURST` at
   once (2 and 20). A bucket of hers, the deployment's as the tenant's is
   (v82) — in `rate_limits` — or the process's own where the tenant's is. It
   is taken first: a request refused for her (429, `"scope": "customer"`)
   takes nothing of the tenant's. On PostgreSQL one statement takes both —
   hers, then the tenant's only if hers admitted it: no statement more than
   v89's.
2. **The storefront's key comes first.** A token is admitted by the tenant's
   bucket only while a quarter of its burst would still go in (10 of 40 at
   the defaults); the key may take it all. So the storefront's own requests,
   sent below its rate, are never refused because of its customers' — they
   take what the key leaves — and a token the tenant refuses is told so
   (`"scope": "tenant"`) without the storefront's rate.
3. **Her turns**: `PASAR_CUSTOMER_TURNS_HOUR` an hour, `PASAR_CUSTOMER_TURNS_BURST`
   at once (60 and 5): a bucket of turns, taken as a turn takes its
   conversation's lease — on PostgreSQL in the lease's own statement, written
   only if the lease was had. A turn refused for anything else (the
   conversation closed, a turn running in it, a budget, its model withdrawn)
   is not counted. One her bucket refuses gives its lease back at once and is
   answered 429, `"scope": "customer"`, with how long until a turn is hers
   again (a minute, at 60 an hour); asked again before then, it is refused
   with no statement and no lease asked for. A streamed turn is refused
   before its stream, as a problem.
4. **Her buckets are kept apart and forgotten.** A bucket's name is `\x1e`,
   its kind and both ids — no tenant's begins with `\x1e` — or, past
   `rate_limits`' 128 characters, a digest of the pair: no migration. A
   bucket not written for an hour has refilled (a burst that would not, the
   settings refuse) and a heartbeat deletes it; a process counting alone
   forgets the refilled ones once it holds 10,000, and looks again once it
   holds twice as many as it kept.
5. **A database that cannot be asked** — `rate_limits` not written, a read
   that fails — leaves her limits to the process a while, as the tenant's
   (v82): her turn is served, or refused with its lease given back, never
   left holding it.

Measured on the same machine as v89 — an Apple M5, PostgreSQL 16.15 —
2026-12-06, on the mock model: v89 and v90 alternating, every run from an
empty database. The machine was not quiet: a training job of its owner's
ran throughout, and a turn cost the server about five times the CPU it did
in v89's measurements (12.0 ms at one client where it was 2.4), and runs
vary more than they did; each pair of runs saw the same machine. Three runs
each of 2,000 turns at one client and seven at sixteen (where three left the
medians to which phase of the job a run fell in), two with the database 1 ms
further off (600 and 2,000 turns), and three each with every turn on its
customer's own token (`--customer-tokens`: her two buckets taken in the
statements her request and her lease run); median, and the range:

| PostgreSQL, one process | v89 | v90 |
|---|---|---|
| 1 client: turns a second | 45.3 (43.3–47.4) | 48.4 (47.8–48.9) |
| … the server's CPU a turn (ms) | 12.8 (12.3–13.5) | 12.0 (11.9–12.1) |
| … a turn, p50 / p95 / p99 (ms) | 20.2 / 30.3 / 38.1 | 19.2 / 27.5 / 32.6 |
| 16 clients: turns a second | 73.9 (72.1–160.2) | 75.3 (72.6–138.2) |
| … the server's CPU a turn (ms) | 14.8 (7.6–15.2) | 14.7 (8.7–15.0) |
| … a turn, p50 / p95 / p99 (ms) | 198.2 / 266.3 / 327.5 | 194.3 / 271.2 / 316.4 |
| further off, 1 client: turns a second | 36.9 (36.2–37.5) | 36.7 (36.4–37.0) |
| … the server's CPU a turn (ms) | 4.95 (4.70–5.20) | 4.90 (4.80–5.00) |
| … a turn, p50 / p95 / p99 (ms) | 23.9 / 31.5 / 36.0 | 23.9 / 31.7 / 35.4 |
| further off, 16 clients: turns a second | 146.3 (140.7–152.0) | 143.6 (139.9–147.3) |
| … the server's CPU a turn (ms) | 8.0 (7.7–8.3) | 8.1 (7.9–8.3) |
| … a turn, p50 / p95 / p99 (ms) | 99.1 / 136.0 / 161.6 | 101.9 / 136.0 / 154.1 |
| her own token, 1 client: turns a second | 94.1 (45.5–123.3) | 95.9 (46.7–113.6) |
| … the server's CPU a turn (ms) | 5.8 (4.3–12.9) | 5.6 (4.7–12.4) |
| her own token, 16 clients: turns a second | 77.4 (75.8–78.1) | 77.4 (74.9–77.5) |
| … the server's CPU a turn (ms) | 14.5 (14.4–14.8) | 14.5 (14.5–14.9) |
| a turn's statements, 1 and 16 clients (further off; her own token) | 10.7, 10.8 (11.05, 10.9; 10.7, 10.8) | 10.7, 10.8 (11.1, 10.9; 10.7, 10.8) |
| conversations' updates that were HOT, 1 and 16 clients | 99.6%, 99.3% | 99.6%, 99.3% |

One customer flooding, beside the storefront's own traffic: a tenant held
to 150 requests a second, bursts of 300; 8 clients on its API key running
600 turns on a model of 20 ms; and one customer on her own token, 4 threads
sending as fast as they could for as long as the clients ran — listing her
conversations, or running turns, a conversation after another — with the
server's own customer limits (2 a second, 20 at once; 60 turns an hour, 5
at once) and 8 provider calls at once. Three runs each, alternating; two
with no flood:

| the key's 600 turns, and the customer flooding | v89 | v90 |
|---|---|---|
| no flood: the key's turns a second | 75.2 (74.9–75.4) | 75.9 (75.5–76.3) |
| … the server's CPU for the run (s) | 6.8 (6.8–6.8) | 6.6 (6.5–6.7) |
| her reads: the key's turns answered | 398 (384–415) | 600 (600–600) |
| … refused (429, the tenant's) | 202 (185–216) | 0 |
| … the key's turns a second | 45.9 (45.8–45.9) | 51.2 (48.2–52.7) |
| … her requests answered, and refused | 1,137 (1,106–1,178), 327 (320–343) | 43 (42–44), 6,076 (5,921–6,077) |
| … her requests a second | 167.9 (166.2–173.3) | 522.3 (478.7–537.7) |
| … the server's CPU for the run (s) | 10.0 (9.6–10.3) | 12.5 (12.1–12.9) |
| her turns: the key's turns answered | 600 (600–600) | 600 (600–600) |
| … the key's turns a second | 54.9 (53.4–55.8) | 51.2 (49.0–52.4) |
| … her turns run | 402 (391–405), in 12 conversations | 5, in 4 |
| … her requests refused | 0 | 5,177 (5,131–5,279) |
| … the server's CPU for the run (s) | 10.1 (10.0–10.5) | 12.1 (12.1–12.7) |

`sniffio`, now in the requirements (below), measured apart: httpcore's look
for the async library it runs under, 20,000 times in a loop, took
40.9–42.7 µs a look without it and 0.45–0.68 µs with it, three runs each — a
provider call makes 4–7.

What it says:

- **A turn costs what it did.** The same statements a turn, 10.7 and 10.8
  — on her own token too, her two buckets taken in the statements her
  request and her lease run anyway — and the same CPU within the runs'
  ranges; the conversations' updates as HOT.
- **One customer no longer takes the others' requests or turns.** Reading as
  fast as she could, she was answered 1,137 times in v89 and the
  storefront's own clients were refused a third of their requests; in v90
  she was answered her burst and her rate — 43 — and they nothing. Running
  turns, she ran 402 of them beside the storefront's 600 in v89, each a
  model call of the storefront's; in v90, 5.
- **Her refusals still cost the server.** A refused request is answered
  without a statement — her refusal remembered — but it is read, its token
  verified and its 429 written: about 1 ms of the server's CPU each here,
  where a turn cost 11. At 500 refused requests a second her flood took a
  third of the others' turns' rate (76 a second to 51); in v89, answered,
  she took about as much, and their requests besides. A refused client
  sends faster than an answered one: what keeps her flood from the server
  is a limit in front of it (below).

What it does not do:

- **Many accounts are many customers.** Her limits are a customer's: a
  storefront that gives accounts to anyone gives anyone as many limits.
  `PASAR_RATE / PASAR_CUSTOMER_RATE` accounts sending as fast as they may —
  5 at the defaults — take everything the key leaves, and the other
  customers are refused with them (in the review: 5 or 10 accounts
  flooding, the key 60 of 60 requests answered, another customer 0–3 of 15).
  Telling a person from her accounts — her address, a device — is the
  storefront's.
- **Her turns at once are not counted.** A bucket bounds what she begins —
  five at once, then one a minute — not what runs: with turns of t seconds,
  at most 5 + t/60 of hers run at once. Counting her live leases in the
  lease's statement would read every conversation of hers on every turn, or
  index a column each turn changes twice (the lease), which would end the
  HOT updates a turn's row gets.
- **Turns, not money.** A turn costs at most what is left of its
  conversation's budget (`PASAR_CONVERSATION_BUDGET_USD`, $0.50), and she
  can open conversation after conversation: 60 turns an hour can cost the
  storefront $30 of its day's budget. A budget of hers in money would read
  her ledger, or write a counter of hers, on every turn (the roadmap's item
  6).
- **One setting for the deployment**, as the tenant's rate is, not a
  storefront's own; the key's quarter is fixed. `PASAR_CUSTOMER_RATE=0`
  turns her requests' limit off and the key's quarter with it: tokens are
  held to the tenant's rate as in v89.
- **A request refused still costs the server** its reading, its
  authentication and its answer — about 1 ms of CPU each in the flood
  above, where a turn cost 11. A body is read and parsed before the caller
  is known, with no cap on its size (as since v75: 19 MiB read, then 401, in
  76 ms, in the review; the roadmap's item 7). A limit in front of the
  service (a proxy, a CDN) is what keeps a flood from reaching it.
- **Opening a conversation is a request**, no more: 2 a second is 7,200 of
  them an hour, each a row.
- **A turn whose lease's answer is lost**, or whose request is cancelled once
  it holds the lease, has been counted, as its lease was taken.

Beside it, two things the routine needed. `sniffio` is in the service's
requirements: httpcore looks for it on every lock it takes, and an import
that fails is looked for again each time (measured above). And
`run_tests.sh` runs the repository's own `.venv` when there is one: a
`python3.12` on the path without the service's requirements had skipped its
suite whole, and said so only in a line of the output.

### Erasing a customer's world (v91)

Through v90 a customer's erasure took what she said and left what was done:
her customer row — her name, email, phone and the digits she verifies with —
her orders' addresses, her cards' last digits, and the reasons and messages
tools wrote for her (a refund's reason, a note to a seller), which the
outbox's tickets quote. Replay left out every customer one of whose writes
had been erased, and with a retention period that came to most of a tenant's
customers in time. And a customer's erasure was one transaction, which a
request is given `PASAR_DB_TIMEOUT` for: one of 40,000 conversations with
2.5 million messages was past it — 503 after 10 s, nothing erased.

v91 erases her world too, keeps it for replay as it was left, and takes the
bound off (`erasure.py`, migration 0006):

1. **Her world, replaced, not deleted.** Her name, email and phone become
   `erased`; the digits `verify_identity` checks become a space, which no
   answer equals (it strips what it is given); her orders' shipping
   addresses `erased`, her payments' card digits none, and the reason or
   message of each refund, return, escalation, seller message, credit grant
   and voucher of hers `erased`, as is a ticket's quoted reason in the
   outbox — which now names its customer: 0006 tags the tickets before it,
   and one a v90 process writes during a rolling upgrade, naming none, her
   erasure finds by its payload and tags. Ids, amounts, statuses, dates,
   tracking numbers, her country, language, tier and store credit stay: the
   tools compute with them, and they are what was done. Her row's version and
   `write_seq` advance, so no slice kept of her is used again; `erased_at` is
   set, and no conversation is opened for her after (409
   `customer-erased`). The tools read her as any customer: her profile
   answers, with `erased` where her name was.
2. **One short transaction, then batches.** Her row is locked, every
   conversation of hers closed and marked erased and `erasing`, the answers
   kept under their keys deleted and her world erased — all or none, 409
   while a turn holds one of hers. Then their text, a batch a transaction —
   at most a thousand conversations (`CHUNK`), and at most 20,000 messages,
   tool calls and actions by their counters (`ROWS`), at least one
   conversation — each bounded as a request is; a batch is chosen and
   locked in a statement of its own, and taken by its ids alone (#80: as
   one statement, or with its rows' mark looked at again, PostgreSQL's
   plans read far more than a batch). A batch of hers a sweep holds is
   waited for, not passed over, so that a 200 means none is left. A batch
   that fails leaves the rest marked: nothing of them is shown meanwhile
   (no messages, no events, no arguments), the erasing process's history
   cache forgot them as they were closed, and the erasure asked again —
   which answers them — a conversation's own erasure, or any process's
   next sweep finishes them. Erased again, her world is erased again if anything
   of hers was written since (a process before v91 can, in a rolling
   upgrade).
3. **An opening and her erasure wait for each other**, and her writes wait
   for neither more than before. An opening reads her row `FOR KEY SHARE` —
   the lock its foreign key's check takes anyway — and her erasure locks it
   `FOR UPDATE`, the one lock that conflicts with it: an opening under way
   holds the erasure up and its conversation is closed with the rest; one
   after waits, and is refused. Her writes still lock `FOR NO KEY UPDATE`
   (#75): a write in progress does not hold up an opening of hers.
4. **A tool call's result digest goes too.** v89 kept it — what replay
   compared — and documented that a guess at a short result could be
   checked against it: the review recovered a customer's card's last four
   digits from a `get_payment` digest in 0.1 s, the rest of that answer
   being kept. Replay runs no erased call, and nothing else reads it: an
   erased call's digest is empty, whether a request, her erasure or a sweep
   erased it — and 0006 empties those of the conversations erased before
   it.
5. **Replay starts her from where she was left.** An erasure that takes a
   write of hers — her world's, a conversation's, a sweep's batch — keeps her
   world as it stands in `world_snapshots` (one row a customer, the latest),
   when no snapshot of hers already covers the write. Replay seeds the
   tenant's start, puts each such customer's rows from her snapshot, and
   runs the calls that read that state or a later one: a write of hers after
   the snapshot is run and compared. A snapshot is taken again only for an
   erased write it does not cover — a sweep's every batch meeting the same
   customers took 991 of them for 16 customers where 16 do. A customer
   with an erased write past her snapshot — erased by a process before
   v91 — is left out, as before.

Measured on the same machine — an Apple M5, PostgreSQL 16.15 —
2026-12-07, on the mock model: v90 and v91 alternating, every run from an
empty database. The training job of v90's measurements had ended (a turn
cost the server 2.3 ms at one client, where there it cost 12.0); the
machine was in use, by its owner's editor and browser. Three runs each of
2,000 turns at one client, and nine at sixteen (three, then six more: the
first three of v91's held the two slowest runs of either version), two
with the database 1 ms further off (600 and 2,000 turns); median, and the
range:

| PostgreSQL, one process | v90 | v91 |
|---|---|---|
| 1 client: turns a second | 201.4 (200.5–208.9) | 201.7 (200.5–202.4) |
| … the server's CPU a turn (ms) | 2.30 (2.30–2.40) | 2.30 (2.30–2.30) |
| … a turn, p50 / p95 / p99 (ms) | 4.5 / 6.3 / 7.0 | 4.6 / 6.2 / 6.9 |
| 16 clients: turns a second | 393.9 (380.0–398.3) | 387.4 (350.6–409.1) |
| … the server's CPU a turn (ms) | 3.30 (3.20–3.40) | 3.30 (3.10–3.40) |
| … a turn, p50 / p95 / p99 (ms) | 37.0 / 49.7 / 62.1 | 37.9 / 50.3 / 59.2 |
| further off, 1 client: turns a second | 35.2 (35.1–35.3) | 34.9 (34.5–35.3) |
| … the server's CPU a turn (ms) | 6.95 (6.90–7.00) | 7.15 (7.00–7.30) |
| … a turn, p50 / p95 / p99 (ms) | 24.5 / 38.1 / 44.5 | 24.9 / 37.0 / 44.6 |
| further off, 16 clients: turns a second | 425.2 (423.8–426.7) | 412.1 (398.0–426.2) |
| … the server's CPU a turn (ms) | 3.00 (3.00–3.00) | 3.05 (3.00–3.10) |
| … a turn, p50 / p95 / p99 (ms) | 33.8 / 43.9 / 57.0 | 34.1 / 50.4 / 65.7 |
| a turn's statements, 1 and 16 clients (further off) | 10.7, 10.8 (11.1, 10.8) | 10.7, 10.8 (11.1, 10.8) |
| conversations' updates that were HOT, 1 and 16 clients (further off) | 100.0%, 99.3% (94.5%, 88.6%) | 100.0%, 99.0% (93.9%, 88.3%) |

A customer erased as the API erases her — a request's bound,
`PASAR_DB_TIMEOUT`, 10 s — on three customers whose rows are written by
SQL, the same for both versions: 60,000 conversations of 20 short messages
and 3 events each; 20,000 and 40,000 of 63 messages, 73 events and 21 tool
calls each (as the load test's conversations have them), each conversation
with a kept answer. Two runs each, alternating, the database copied from
its template as files and checkpointed before each:

| a customer erased (10 s a transaction) | v90 | v91 |
|---|---|---|
| 60,000 conversations, 1.2 million messages | past it after 10.1 s, nothing erased (both runs) | 5.7, 11.9 s: closed in 0.7, 3.3 s; 67 batches, the longest 0.40, 0.35 s |
| 20,000 conversations, 1.26 million messages | past it after 10.2 s, nothing erased | 24.2, 30.2 s: closed in 1.1, 1.0 s; 66 batches, the longest 1.0, 1.5 s |
| 40,000 conversations, 2.52 million messages | past it after 10.1–10.2 s, nothing erased | 59.2, 73.9 s: closed in 1.0, 2.4 s; 131 batches, the longest 1.0, 2.2 s |

Before v91 was built, on the machine when it was quieter, v90 erased the
first in 3.3–3.5 s and the second in 6.3–7.0 s, and the third not within
its bound (28.8–101.9 s with none); on the machine as it was for these
runs, none of the three within it.

A sweep alone — 30 days — of v89's backlog, rebuilt by v90's load test (16
clients, a key on every turn) and aged 60 days: 20,672 conversations, 1.29
million messages, 428,570 tool calls, 102,000 of them writes by 16
customers; then the tenant replayed. Three runs each, alternating, twice:
the database copied from its template through the WAL (PostgreSQL's
default), then as files and checkpointed first:

| a sweep, and replay after it | v90 | v91 |
|---|---|---|
| conversations erased a second, copied through the WAL | 814 (516–1,138) | 597 (349–626) |
| … copied as files, checkpointed first | 373 (309–410) | 422 (334–519) |
| snapshots kept | — | 16 |
| replay: customers left out, started from a snapshot | 16, — | 0, 16 |
| … their world as replay leaves it, the database's | — | yes |

The two sets disagree, and the rate fell run by run in both versions in
both sets: a sweep deletes 2.8 million rows, and what each run found the
machine doing moved its rate more than the version did.
Its statements, profiled (`pg_stat_statements`, a sweep each, v91, v90,
v91): v90's, each the same number of times, and one more a batch — which
of the batch's writers no snapshot covers — 2.8 and 3.4 s of v91's 54 and
65 s of statements (413 batches, none of them finding a writer after the
first few); v90's took 58 s. And 16 snapshots, 0.01 s.

What it says:

- **A turn costs what it did**: the same statements, the server's CPU and
  the latencies within each other's ranges at every load. At sixteen
  clients v91's first three runs held the two slowest of either version;
  the six more each made after had none. Conversations' updates were HOT
  0.3 to 0.6 points less often: its row is a column wider, and the
  indexes added are on columns a turn does not write.
- **A customer of any size is erased, each transaction within a request's
  bound**: on this machine v90 erased none of the three within its 10 s;
  v91 erased all, its longest transaction 3.3 s (a closing of 60,000
  conversations). The request lasts as long as its batches: a minute and
  more for 2.5 million messages. Each transaction is bounded; the request
  is not.
- **A sweep costs what it did, and one statement a batch more**, about a
  twentieth of its statements' time here; the rate it erased at was the
  machine's, within each set of runs as much as between versions.
- **Replay covers what it left out**: the 16 customers whose writes the
  sweep erased were left out by v90's replay; v91's starts them from their
  snapshots, and their world as it leaves it is the database's.

What it does not do:

- **Ids, amounts and dates stay**, and so do tracking numbers, her country,
  language, tier, joining date and store credit: what was done, which the
  tools and replay need. An id is kept as the storefront gave it: one that
  is an email address stays one.
- **Replay does not check the calls before a snapshot**: it starts her from
  the snapshot, which it takes as given.
- **A customer erased before v91 has no snapshot**, and replay leaves her
  out as v90 did.
- **Another process's caches** keep her old rows (its slice cache) and her
  conversations' messages (its history cache) until they are evicted or it
  restarts — never used again: her `write_seq` moved and her conversations
  are closed. The erasing process forgets both.
- **Her closing is one statement over all hers**: 60,000 conversations
  closed in 0.7–3.3 s above. A customer of some hundreds of thousands
  would be past a request's bound in it (not measured); the CLI's
  `erase-customer` has none.
- **Erased from the tables, not at once from the disk**, as v89 says.
- **A process before v91 does not know `erased_at` or `erasing`**: it
  erases a customer as v90 did (no world), opens a conversation for one
  erased, and shows the text of a conversation closed for erasure that a
  batch has not reached. In a rolling upgrade, erase customers once every
  process is v91.

### A body bounded before it is read (v92)

Through v91 a request's body was read and parsed before its caller was
known, and had no cap: v90's review sent 19 MiB with no key, and the
service read all of it before it answered. And a streamed turn read its
provider's stream a piece at a time, each piece a wake of the event loop:
64 streams of a piece every 5 ms were more than one process read in time
(v87).

v92 was built outside these sessions and merged as it was; v93's reviews
took it too, and it is fixed, measured and documented with v93. It puts a
guard in front of the API (`app.RequestGuard`, plain ASGI):

1. **The caller from the headers.** On `/v1/*` (a CORS preflight aside) the
   operator's token, a tenant's key or a customer's token is checked
   before a byte of the body is read: none, or a wrong one, is 401 (404 for
   the admin API when it is off). A key the process has looked up within
   30 s is taken from its cache there and then (`KeyCache.peek`); another
   is looked up on a worker thread, as the handler did. The caller found is
   the request's: the handler does not look it up again.
2. **A cap on the body** (`PASAR_MAX_BODY_BYTES`, 131,072 bytes; 0: none):
   past it by its Content-Length, 413 with none of it read; chunked, 413
   once what came is past it; counted
   (`pasar_rejections_total{reason="payload_too_large"}`). v92 set 65,536,
   which refused the API's own longest message — 8,000 characters, each an
   emoji as Python's `json.dumps` writes it, 96,015 bytes (#81).
3. **A stream read in fewer pieces, if asked** (`PASAR_STREAM_COALESCE_MS`,
   0 to 1,000; 0 by default): once a step's first text has come, the
   provider's stream is read at most once that many milliseconds; the
   first text is sent as it comes.

Measured on the Apple M5, PostgreSQL 16, on the mock model: v91 and v92
(as merged) alternating, every run from an empty database. Two sets, a day
apart, the machine in use for both — the second busier: three runs each of
2,000 turns at one and sixteen clients, and on each worker's customer's
own token (which the guard verifies before the body is read); two with the
database 1 ms further off (the first set); median, and the range:

| PostgreSQL, one process | v91 | v92 |
|---|---|---|
| 1 client: turns a second (2026-12-08) | 195.0 (194.4–205.7) | 187.0 (184.7–193.5) |
| … again (2026-12-09) | 192.6 (183.2–193.7) | 186.3 (182.5–191.7) |
| … the server's CPU a turn (ms), each set | 2.40, 2.40 | 2.40, 2.50 |
| … a turn, p50 / p95 / p99 (ms), each set | 4.7 / 6.5 / 7.5; 4.7 / 6.6 / 10.3 | 4.9 / 6.7 / 10.2; 4.8 / 6.9 / 12.5 |
| 16 clients: turns a second (2026-12-08) | 399.7 (387.0–403.0) | 369.7 (347.7–398.2) |
| … again (2026-12-09) | 388.0 (339.7–391.8) | 372.2 (353.0–379.2) |
| … the server's CPU a turn (ms), each set | 3.20, 3.30 | 3.30, 3.40 |
| on her token, 1 client: turns a second, each set | 185.6, 178.5 | 182.9, 181.3 |
| on her token, 16 clients: turns a second, each set | 357.3, 375.1 | 386.7, 340.8 |
| further off, 1 / 16 clients: turns a second | 40.3, 409.3 | 39.8, 410.6 |
| a turn's statements, 1 and 16 clients | 10.7, 10.8 | 10.7, 10.8 |

A big body, sent to one server on SQLite: 19 MiB to `POST
/v1/conversations`, written 64 KiB at a time until an answer came; two
sets of five of each kind, the medians:

| 19 MiB | v91 | v92 | v93 |
|---|---|---|---|
| no key | 422 in 19.6, 22.6 ms; all of it read | 401 in 0.46, 0.34 ms | 401 in 0.46, 0.35 ms |
| a wrong key | 422 in 20.5, 22.8 ms; all of it read | 401 in 0.46, 0.25 ms | 401 in 0.47, 0.35 ms |
| its key, a Content-Length | 422 in 20.5, 24.4 ms; all of it read | 413 in 0.48, 0.43 ms | 413 in 0.49, 0.49 ms |
| its key, chunked | 422 in 24.2, 25.0 ms; all of it read | 413 in 0.65, 0.71 ms | 413 in 0.71, 0.47 ms |
| sent before the answer | 19 MiB | 0.19–0.31 MiB | 0.25–0.31 MiB |
| the server's CPU a request | 10–20 ms | under one of `ps`'s 10 ms ticks | under one tick |

v91 answered 422 to all of them, a key or none: the body was read and
parsed — and found not to be JSON — before its key was looked at. What was
sent before v92's answer is what the sockets' buffers took; the server
read none of it with a Content-Length, and at most the cap chunked.

64 streams at once on a stand-in provider sending a piece every 5 ms
(v87's), 3,840 turns, four runs each (2026-12-08 and -09):

| 64 streams | v91 | v92 | v92, `PASAR_STREAM_COALESCE_MS=25` |
|---|---|---|---|
| turns a second | 96.8 (42.6–118.9) | 99.1 (87.9–109.5) | 115.8 (112.2–118.2) |
| the server's CPU a turn (ms) | 7.35 (5.70–15.00) | 7.00 (6.30–7.80) | 5.70 (5.50–6.00) |
| the first text, p50 / p95 / p99 (ms) | 351 / 1,155 / 1,560 | 336 / 1,148 / 1,488 | 335 / 501 / 1,188 |
| a turn, p50 / p95 / p99 (ms) | 520 / 1,322 / 1,736 | 493 / 1,321 / 1,671 | 508 / 698 / 1,365 |

What it says:

- **A refusal costs what its headers cost.** 19 MiB with no key, a wrong
  one, or past the cap: v91 read all of it, 20–25 ms and 10–20 ms of CPU a
  request; v92 answered in under a millisecond, reading none of it.
- **A turn costs about what it did**: the same statements; the server's
  CPU the same or 0.1 ms more. v92's median was under v91's in both sets,
  3–4% at one client — the ranges apart in the first set, overlapping in
  the second — and 4–8% at sixteen, the ranges overlapping in both; on her
  token the two crossed from one set to the other. The machine was in
  use; a pair of runs saw the same machine, a set may not have.
- **Coalescing reads, at 25 ms, cut the server's CPU a streamed turn by a
  fifth** where the provider sends a piece every 5 ms, and the slowest
  first texts with it (p95 1,148 → 501 ms): the process kept up. The first
  text at the median is unchanged; off by default, v92 reads as v91 did,
  within the runs' ranges.

What it does not do:

- **A key not in the process's cache is looked up** on a worker thread
  before the body is read, as the handler did after it; a wrong one is
  remembered 30 s, as a right one is. Many different wrong keys cost a
  lookup each: a customer's limits count only callers that are known.
- **A body under the cap is read whole** before the handler runs: 128 KiB a
  request at most.
- **Coalescing is off unless set**, and costs a streamed step's text up to
  its interval after the first.

### An outbox relay (v93)

Through v92 a ticket waited in the outbox until a program of the operator's
own read it (`GET /v1/admin/outbox`) and acknowledged it
(`POST /v1/admin/outbox/ack`): the service kept tickets, and delivering
them — trying a helpdesk that was down again, not sending one twice,
signing what was sent — was that program's to get right. Since v91 her
erasure rewrites what a ticket quotes, and a poller that had read it had
been told nothing.

v93 delivers them (`relay.py`, migration 0007):

1. **A tenant's helpdesk, set by the operator.**
   `PUT /v1/admin/tenants/{id}/helpdesk {"url"}` (or `helpdesk TENANT
   --url`) answers a key id and a key, shown once. The key is derived from
   `PASAR_RELAY_SECRET` and the helpdesk's row (key id, tenant, a salt), as
   a token key is from its own secret (v88): the database holds none. The
   URL is https — a ticket quotes what a customer said — or http to this
   host alone; it is shown again as its origin (`https://desk.example/...`):
   a webhook's path is often its credential. A tenant with a helpdesk has
   its tickets delivered, and the poller's listing leaves them out; one
   without is polled as before; a helpdesk removed gives its tenant's
   tickets back to the poller.
2. **Each ticket POSTed, signed.** Its JSON — event id, tenant, topic, when,
   payload — with `Pasar-Signature: k=<key id>,t=<unix time>,v1=<HMAC-SHA256
   of "t." and the body>`; `relay.verify()` is what a receiver runs, over
   the body as received, five minutes either way. The same ticket has the
   same `event_id` every attempt: a receiver drops a repeat by the body's,
   which is signed (`Pasar-Event-Id` repeats it, unsigned, for a log).
3. **Tried again, then given up on.** A 2xx delivers it — its status: a
   body read after it that is slow does not undo it. Anything else —
   another status, a redirect (not followed), a connection refused, a
   timeout — is tried again after 10 s, doubled each time to an hour at
   most, each wait a random half to all of it, or after a longer
   `Retry-After` (an hour at most). After `PASAR_RELAY_ATTEMPTS` (24: 7.7
   to 15.4 hours of waits) it is given up on — kept, listed
   (`GET /v1/admin/outbox?failed=true`, with its attempts and why: a status
   or an exception's name, never what the helpdesk said) and sent again
   only when the operator asks (`POST /v1/admin/outbox/retry`).
4. **A helpdesk that fails waits.** Its next ticket is not sent until a wait
   of its own has passed — 10 s doubled for each failure in a row, an hour
   at most, a longer `Retry-After` — and the rest of its tickets in the
   batch are put back untried, no attempt counted: a helpdesk that is down
   is sent one ticket a wait, not every ticket it has due (the review's
   down helpdesk with a backlog was sent 80 a second). Its failures and
   its wait are shown (`GET .../helpdesk`).
5. **Every process relays; each ticket at least once.** Each process's
   relay looks every `PASAR_RELAY_SECONDS` (2). A claim chooses and locks
   up to 10 due tickets, 5 of a tenant at most, tenants in turn from the
   one after the last served, passing over those another claim holds
   (`SKIP LOCKED`) — one statement — and moves their due time to a lease's
   end in the next (#80); it commits, and sends them with no transaction
   open. Each is read again just before it is sent, as it is then and only
   if it is still this claim's, and what became of it is written after,
   each a statement of its own (autocommit). A send ends within
   `PASAR_RELAY_TIMEOUT` (10 s) whatever the helpdesk does — the whole of
   it, under asyncio's `wait_for`, its name's lookup too — and the lease
   (110 s) holds every send of a batch: a send is not begun less than two
   bounds before its lease ends, by the clock that set it. A process that
   dies leaves its batch to be claimed again when the lease ends:
   delivered at least once, under the same event id.
6. **Her erasure tells the helpdesk.** v91 erases what her tickets quote; a
   ticket sent before her erasure, or whose send had begun as it
   committed, was delivered with it (one sent after is read as it is then:
   erased). Her erasure writes one more ticket, `customer.erased`, naming
   her and every ticket of hers by id — due a minute after the lease of
   any of hers a relay may be sending then, so it comes after them. What
   the helpdesk erases is its own to do.
7. **What the operator sees.** `pasar_outbox_deliveries_total{outcome}` —
   delivered, retry, failed, put_back, and gone (another's by the time it
   was sent or written: acknowledged, or claimed again) —,
   `pasar_outbox_send_seconds`, and `pasar_outbox_delay_seconds` from a
   ticket's writing to its delivery. With `PASAR_RELAY_SECONDS=0` no
   process relays on its own, and `python -m pasarbench.service relay`
   sends what is due, once, from a scheduler. With no `PASAR_RELAY_SECRET`
   nothing is sent and a helpdesk is not set (409).

Measured on the Apple M5, PostgreSQL 16, 2026-12-09, on the mock model:
v92 and v93 alternating, and v93 with its relay on — a stand-in helpdesk
answering every ticket 204 after 20 ms, every tenant's (`load_test.py
--helpdesk 20`) — every run from an empty database. Three runs each of
2,000 turns at one and sixteen clients, two with the database 1 ms
further off; median, and the range:

| PostgreSQL, one process | v92 | v93 | v93, its relay on |
|---|---|---|---|
| 1 client: turns a second | 200.7 (197.7–201.4) | 200.0 (199.5–201.4) | 190.5 (185.8–194.3) |
| … the server's CPU a turn (ms) | 2.30 (2.30–2.30) | 2.30 (2.30–2.30) | 2.50 (2.50–2.60) |
| … a turn, p50 / p95 / p99 (ms) | 4.6 / 6.3 / 6.9 | 4.6 / 6.3 / 6.8 | 4.8 / 6.7 / 7.7 |
| 16 clients: turns a second | 403.3 (397.1–408.7) | 392.5 (387.9–405.7) | 387.1 (385.0–387.4) |
| … the server's CPU a turn (ms) | 3.20 (3.10–3.20) | 3.20 (3.20–3.30) | 3.30 (3.30–3.30) |
| … a turn, p50 / p95 / p99 (ms) | 35.8 / 48.8 / 59.8 | 36.1 / 50.6 / 67.0 | 38.0 / 49.4 / 59.2 |
| further off, 1 client: turns a second | 36.0 (35.7–36.2) | 35.8 (35.8–35.9) | — |
| … the server's CPU a turn (ms) | 6.65 (6.50–6.80) | 6.70 (6.70–6.70) | — |
| further off, 16 clients: turns a second | 435.6 (433.8–437.4) | 432.2 (432.0–432.5) | — |
| … the server's CPU a turn (ms) | 2.90 (2.90–2.90) | 2.90 (2.90–2.90) | — |
| a turn's statements, 1 and 16 clients (further off) | 10.7, 10.8 (11.1, 10.8) | 10.7, 10.8 (11.1, 10.8) | 11.3, 11.0 (its relay's among them) |
| tickets a run, delivered, sent more than once | — | — | 500, 500, none |
| … written to delivered, p50 / p95 (s), 1 client | — | — | 1.8 / 2.5 (1.7–2.8 / 2.4–3.6) |
| … 16 clients | — | — | 5.6 / 9.3 (5.6–5.9 / 9.2–9.6) |
| … the last delivered after the last turn (s), 1 and 16 clients | — | — | 2.7–3.7, 9.7–10.1 |

A backlog drained: 20 tenants with a helpdesk each, 1,000 tickets each,
sent by one or three processes running `python -m pasarbench.service
relay` at once, to the same stand-in; two runs of each:

| 20,000 tickets | helpdesk answers at once | … after 20 ms |
|---|---|---|
| one process: tickets a second | 1,345, 1,396 | 37.8, 38.0 |
| … its CPU a ticket (ms) | 0.43, 0.42 | 2.28, 2.21 |
| three processes: tickets a second | 3,847, 3,832 | 116.0, 118.7 |
| … their CPU a ticket (ms) | 0.53, 0.54 | 1.97, 1.58 |
| statements a ticket | 2.4 | 2.4 |
| delivered, each in one attempt | all, every run | all, every run |

A ticket is two statements — read again before its send, its outcome
after — and a batch of ten two more (chosen and locked; its lease) and its
transaction's BEGIN and COMMIT. A relay's CPU a ticket was five times as
much with the helpdesk 20 ms away: profiled, 300 tickets made the same
980,558 Python calls either way, each costing more — the process ran in
bursts 20 ms apart — not more of them.

A claim with nothing due but one tenant's five, among tenants with a
helpdesk and 100,000 tickets delivered (PostgreSQL, 50 claims each):
1.38 ms at the median with 1,000 tenants (1.24–11.5), 4.95 ms with 5,000
(4.63–13.6) — each tenant with a helpdesk looked at, by its index, in the
one statement; on SQLite, a statement a tenant, the review measured 18 and
90 ms.

The reviews' reproductions, on the code as released (SQLite and
PostgreSQL): a helpdesk answering 503 with `Retry-After: 60` and 2,000
tickets waiting was sent one request in 5 s, where it was sent 400; a
tenant whose helpdesk is well, beside one that hangs (a bound of 0.5 s),
had its 200 tickets delivered in 6 s, where it had 55.

What it says:

- **A turn costs what it did with its relay off**: the same statements,
  the server's CPU the same, the latencies within each other's ranges.
  With the relay on, the process also sends a ticket every four turns: 0.2
  ms of the server's CPU a turn at one client, 0.1 at sixteen, and 5% of
  the turns a second at one client, 1% at sixteen.
- **Every ticket was delivered once.** 3,000 in the load runs and 160,000
  in the drains: none sent twice, none given up on.
- **One process's relay sends one ticket at a time** (v94 sends a claim's
  at once: [below](#what-grew-with-the-data-v94)). At a helpdesk 20 ms
  away that is 38 a second, and the load test's turns wrote 48 a second at
  one client and 97 at sixteen: the tickets waited, 5.6 s at the median at
  sixteen clients, and the relay finished 10 s after the last turn. Three
  processes sent three times as many.
- **A helpdesk that fails costs its own tickets, not another's**: sent
  one ticket a wait, and its tenant passed over meanwhile.

What it does not do:

- **Send to several helpdesks at once.** A batch's tickets are sent one
  after another: a process's relay sends as many a second as one helpdesk
  answers, and a helpdesk that hangs holds its batch's other tenants up
  for a bound (10 s) each time it is tried. More processes send more.
- **Deliver once, or in order.** At least once: a relay that dies, or a
  send whose answer is lost, sends it again under the same `event_id`. A
  ticket tried again comes after tickets written after it.
- **Keep clocks together.** A lease and a due time are each process's own
  clock's; a send is begun only two bounds before its lease ends by the
  clock that set it, and her notice waits a minute past a lease for clocks
  that differ by less.
- **Take back what was sent.** A ticket whose send had begun when her
  erasure committed was delivered with her words; the notice that follows
  names it, and what the helpdesk then erases is its own to do. An
  operator's acknowledgement of a ticket being sent does not stop the
  send (it is counted gone).
- **Keep what a helpdesk said**: its status, or the exception's name,
  alone.
- **Refuse an internal address.** A helpdesk's URL is the operator's to
  set, and can name any https host, or one whose name is later pointed
  inside; the relay does not follow redirects and keeps none of the
  answer.
- **List a poller's tickets by an index of its own.** The poller's
  listing passes over the tickets of tenants with a helpdesk by reading
  them: 11 ms and 2,126 buffers to list a tenant's 10 beside 100,000
  waiting for 1,000 helpdesks (the review's measurement).
- **Upgrade in one step.** A v92 process does not relay, and its erasure
  writes no notice; during a rolling upgrade, set helpdesks once every
  process is v93.
- **Count an attempt exactly when the database fails mid-batch.** The
  untried tickets are put back as the batch ends, if the database takes
  the statement; if not, they wait for their lease with an attempt
  counted that was not made.

### What grew with the data (v94)

v94 looked for what still took time. Every endpoint timed at one client,
one after another, on a database the load test had filled (838
conversations, 40,903 messages, 16,866 tool calls, 2,003 tickets
waiting), PostgreSQL on the same Mac:

| request | p50 ms |
|---|---|
| `GET /healthz` | 0.38 |
| `GET /readyz`, `/metrics` | 0.70, 0.68 |
| a conversation, its messages, events, tool calls | 0.90, 1.19, 1.30, 1.12 |
| the conversations listed | 1.59 |
| `GET /v1/usage` | 5.50 |
| a conversation opened | 2.05 |
| a turn (the mock agent), streamed | 2.61, 2.39 |
| a conversation erased | 2.08 |
| a customer erased | 69 |
| a tenant made (`synthetic:50`) | 56 |
| replay of the tenant (16,806 calls) | 3,670 |
| a process started, to ready | 368 |

A request is an HTTP round trip (0.38 ms for one that does nothing) and
one to a dozen statements; a turn's 2.3 ms of the server's CPU is what
v80–v86 left of it. Nothing there is two hundred times what it could be.
What was, grew with the data:

- **A daily budget summed the tenant's day.** Before every turn — in its
  lease's statement — and before every step, a tenant with a daily budget
  had its day's ledger summed: on this database a turn took 10.4 ms with
  one and 3.5 without; with a million ledger rows that day, 164 ms. And
  each step's sum was a connection of its own — BEGIN, the sum, ROLLBACK
  — so a turn with a budget ran 20 statements where one without ran 10.7.
- **The usage report summed the whole ledger**, by model or by day: 4 ms
  here, 51 ms at a million rows.
- **The relay sent one ticket at a time** (v93): 34 a second to helpdesks
  20 ms away, whatever how many there were.

What v94 changed:

1. **The ledger summed by day, by the database** (`spend_days`, migration
   0008). A row per tenant, UTC day and model — at most 16 of them, so
   that a busy tenant's calls do not all wait on one row's lock: on
   PostgreSQL a session's own (`pg_backend_pid() % 16`), on SQLite by the
   ledger row's id — holding the calls, tokens and cost, kept by a trigger
   on the ledger as each row is written, whoever writes it (a v93 process
   during an upgrade too). What a tenant spent today is its rows of today
   — tens, by their primary key — and the usage report by model or by day
   reads them. Migration 0008 takes the ledger's lock, makes the table and
   the trigger, and sums the ledger already written, in one transaction:
   no row is summed twice or missed; the ledger's writers wait while it
   sums.
2. **A turn's budget checked by its own statements** (PostgreSQL). Its
   lease's statement says what the tenant had spent as the lease was
   taken (`pasar_spent`), and each step's statement what the step found
   (`batched.STEP_SPENT`: spend_days as the statement's snapshot has it,
   to which the turn adds the call's cost) — the check before each step
   reads no statement of its own. SQLite reads the day's spend before each
   step, from spend_days.
3. **A claim's tickets sent at once** (`relay.py`). A claim takes 50 (five
   a tenant, tenants in turn, as before); its tenants are sent to at once
   on the relay's event loop, and a tenant's tickets in stages: all at
   once to a helpdesk that has not failed since it last delivered one; to
   one that has, one alone until one is delivered, then the rest at once —
   a helpdesk that is down is still sent one ticket a wait. A stage's
   tickets are read again in one statement just before they are sent, and
   those delivered written in one, each counted only if it was written; a
   helpdesk that fails several at once is paused as for one failure more.
   The lease holds two stages and two bounds more (4 × the timeout, where
   it held eleven sends); a stage is begun, and its tickets sent once they
   are read, only while two bounds are left. The statements run on a
   thread of the relay's own, one after another — the relay holds one
   connection at a time, as it did — and a name's lookup on a pool of
   twice a claim's sends.

**Measured** on the Mac beside v93 (a `git archive` of 3ce838c), PostgreSQL
16, each run on an empty database or on a copy of the same filled one:

A daily budget as the day's ledger grows — a tenant's ledger rows of that
day (the filled database's, then 100,000 and 1,000,000 more by SQL), 20
turns one at a time and 20 usage reports:

| rows today | a turn, v93 → v94 | usage, v93 → v94 | the day's spend read (server), v93 → v94 |
|---|---|---|---|
| 24,846 | 10.4 → 3.6 ms | 3.96 → 1.06 ms | 2.1 ms → 2 µs |
| 124,846 | 26.8 → 3.7 ms | 8.54 → 1.08 ms | 5.9 ms → 3 µs |
| 1,024,846 | 164.5 → 3.7 ms | 50.5 → 1.07 ms | 40.0 ms → 3 µs |

(p50s; the read's own time from `EXPLAIN ANALYZE`, its round trip from the
client 37.2 ms → 0.058 ms at a million rows, the same sum to the
picodollar.) With no budget the same turns took 3.47 ms in v93 and 3.56
in v94; in v94 a budget costs a turn nothing more. Migration 0008 on the
million rows: 0.67 s, the process's start included. After the reviews'
fixes, again: a turn 3.56 ms on the filled database and 3.67 ms with a
million rows more, the usage report 1.05 and 1.03 ms, 0008 0.66 s.

The load test (2,000 turns, 3 runs each at 1 and 16 clients, 2 each with
the database 1 ms further off; `b`: every tenant a daily budget it does not
reach, `--daily-budget`), v94 as the reviews left it:

| | turns/s | server CPU ms a turn | p50/p95/p99 ms | statements a turn |
|---|---|---|---|---|
| 1 client, v93 | 199.6 (198.3–199.7) | 2.3 (2.3–2.3) | 4.6/6.4/6.9 | 10.7 |
| 1 client, v94 | 197.9 (193.7–200.9) | 2.3 (2.3–2.4) | 4.6/6.3/6.9 | 10.7 |
| 1 client, v93 b | 121.9 (119.4–123.2) | 3.0 (3.0–3.0) | 7.9/10.3/12.1 | 20.0 |
| 1 client, v94 b | 194.1 (192.4–194.4) | 2.3 (2.3–2.4) | 4.7/6.5/7.0 | 10.7 |
| 16 clients, v93 | 400.9 (399.6–421.2) | 3.3 (3.1–3.3) | 36.6/47.3/54.0 | 10.8 |
| 16 clients, v94 | 401.0 (392.7–406.1) | 3.2 (3.2–3.3) | 36.6/47.7/55.7 | 10.8 |
| 16 clients, v93 b | 292.2 (286.9–297.8) | 4.5 (4.5–4.6) | 51.6/65.6/73.3 | 20.1 |
| 16 clients, v94 b | 393.4 (388.1–401.9) | 3.3 (3.2–3.3) | 37.4/47.8/55.9 | 10.8 |
| 1 client, 1 ms off, v93 | 35.4 (35.3–35.5) | 6.9 (6.8–7.0) | 24.2/37.2/43.0 | 11.1 |
| 1 client, 1 ms off, v94 | 35.8 (35.8–35.9) | 6.6 (6.6–6.6) | 24.0/36.3/43.4 | 11.1 |
| 16 clients, 1 ms off, v93 | 433.9 (429.7–438.0) | 2.95 (2.9–3.0) | 33.2/42.5/53.3 | 10.8 |
| 16 clients, 1 ms off, v94 | 430.9 (428.3–433.5) | 2.9 (2.9–2.9) | 33.5/42.7/52.1 | 10.8 |

(Before the reviews' fixes, a set of the same runs: a budgeted turn
190.8 and 379.5 a second at 1 and 16 clients where v93's 120.0 and 286.8,
the rest within each other's ranges.) Every run replayed identically. The trigger costs the database 6 µs a
ledger row (13.7 µs an insert with it, 7.7 without, 5,000 each in four
alternating rounds) — a turn's three model calls, 18 µs.

The relay (`python -m pasarbench.service relay` draining a backlog, one
process, the load test's stand-in helpdesk, 2 runs each):

| | v93 tickets/s | v94 tickets/s | CPU ms a ticket | statements a ticket |
|---|---|---|---|---|
| 20 helpdesks 20 ms away, 2,000 tickets | 34.2–37.7 | 678.4–692.0 | 2.28–2.36 → 0.71–0.73 | 2.41 → 0.49 |
| one helpdesk 20 ms away, 500 | 33.4–35.5 | 134.4–142.1 | 2.69–2.80 → 1.61–1.87 | 2.82 → 1.22 |
| 20 helpdesks answering at once, 20,000 | 1,390–1,402 | 1,296–1,306 | 0.40–0.41 → 0.50–0.51 | 2.40 → 0.48 |

Each ticket delivered once, at its first attempt; v94 as the reviews left
it (its statements on a thread of their own). A helpdesk that answers at
once is not sent to faster: the relay's own work a ticket — the request,
its signature — is what is left, and fifty at once, with a thread's hand
over for each stage's statements, cost it 22–26% more CPU a ticket than
one at a time, 7% fewer tickets a second. (Before the fixes, its
statements on the loop: 1,253–1,346 a second, 9–17% more CPU; keeping
fifty connections, not httpx's twenty, was slower still: 1,217–1,226 a
second where the same set ran v94 at 1,315–1,334 and v93 at 1,315–1,334.)

What it does not do:

- **Sum the usage report by conversation from spend_days.** By
  conversation it still sums the tenant's ledger.
- **Send one helpdesk more than five at once.** A tenant's backlog drains
  at five a stage, a process: 134–142 a second 20 ms away.
- **Run the relay's statements at once.** They run one at a time on a
  thread of their own: a statement held up (a lock, a slow database)
  holds up the claim's other statements — their outcomes written later,
  their next stages begun later — but not their sends.
- **Read a budget before each step.** A turn checks it against what its
  last statement found and the call it made since: another turn's call
  that ended in between is seen at its next step. A budget is overshot by
  one call more a running turn than v93's read before each step let
  through (the review's: a turn of a tenant at $10 a day ran a second
  call, $10.001338 spent, where v93 stopped it at $10.001246). A turn
  whose day turns between its steps reads the new day's spend.
- **Shrink spend_days.** Its rows stay as the ledger's do: 16 a tenant,
  day and model at most.
- **Migrate without holding the ledger's writers.** 0008 sums the ledger
  with its writers waiting: 0.67 s here for a million rows; the review
  held a step's ledger row 0.85 s at 2 million rows (430 MB) and 3.15 s
  at 16 million (3.3 GB, cached) — at about 40 million a v93 process's
  step would pass its statement timeout (8 s). A process of v94's started
  before the migration is not ready (`/readyz` 503) until it has run.
- **Replay faster.** 3.7 s for 16,806 calls, a call at a time through the
  tools on a scratch SQLite, as before.

### A conversation's prefix kept for its provider's cache (v95)

The roadmap's first item asked for prompt caching per conversation on the
providers that take a key, and for the policy's preload/JIT choice per
tenant, "both measured in the benchmark". v95 measured first. What the
benchmark's runs of each model had served from their provider's cache
(every step's usage in `traces/V-*/full`, summed):

| model (the trace's name) | prompt tokens served from the provider's cache |
|---|---|
| gpt-6-luna | 87.7% |
| mimo | 85.6% |
| dsk-flash | 83.4% |
| mimo-v2.6-pro | 82.4% |
| dsk | 82.2% |
| hy3 | 80.0% |
| longcat-2.0 | 79.3% |
| glm | 77.8% |
| minimax-m3 (OpenCode Go, Anthropic's messages API) | 76.2% |
| grok | 62.1% |
| kimi-k2.6 | 56.1% |
| claude-haiku-5-5 (OpenCode Go, Anthropic's messages API) | **0.9%** (59,392 of 6,516,353) |

MiniMax through the same endpoint and API caches with nothing marked;
Claude, as Anthropic's API does, only up to a block marked
`cache_control`, and the benchmark's backend marks none.

The keys were already sent: the service builds its requests with the
benchmark's own backends (v81), which send xAI's `x-grok-conv-id` (v56)
and OpenCode Go's `x-opencode-session` (v73), one id a conversation.
OpenAI's `prompt_cache_key` would be the next, for a model at OpenAI
itself — none is offered (the price book has none). And JIT was never
run: the traces hold 19,401 episodes in preload, 4,599 in preload-named and
none in jit. What was left:

- **The bytes changed at every turn on PostgreSQL.** A tool call's
  arguments are kept as JSONB, which keeps an object's keys shorter first.
  Within its turn the service sent a call as the model made it; from the
  next turn on, as the database kept it — `{"reason", "order_id"}` where
  the model wrote `{"order_id", "reason"}` — and the next turn's first
  request differed from the one before it from that message on: nine of
  the agent's twenty tools. SQLite's JSON text keeps the order given
  (WHAT_FAILED #84).
- **Claude cached nothing** unmarked; the cost table above priced it as
  if nine in ten were cached.
- **A tenant could not choose its policy mode**; the deployment chose for
  every tenant (`PASAR_POLICY_MODE`).

What v95 changed:

1. **A call sent as it is kept.** A step's statement returns the message
   as the database stored it (PostgreSQL: its RETURNING; SQLite: the text
   it was given), and the turn sends that from its next step on — the
   bytes every later turn reads back or keeps. A request of a conversation
   begins, byte for byte, with the request before it: from step to step,
   from turn to turn, from the history a process kept, from one another
   process read back, streamed or not, in each API's format (checked on
   both databases, three APIs, nine requests each).
2. **Claude's requests marked** (`models.marked`, `cache_marks`). The
   system prompt goes as one text block marked `cache_control`
   (`ephemeral`), and so does the conversation's last block; a customer's
   text goes as a text block in every request, so that the block marked in
   one request is the same bytes, unmarked, in the next. Two marks of the
   four a request may carry. On by default for the messages API at
   `api.anthropic.com`; set per model in `PASAR_MODELS_FILE`
   (`deploy/models.example.json` sets it for Claude through OpenCode Go). A
   conversation's `model_settings` records that its model marks. The
   benchmark's backends are unchanged: what the benchmark sends, and so
   what it measured, is as it was.
3. **A policy mode per tenant** (`tenants.policy_mode`, migration 0009;
   `GET|PUT /v1/policy`, `policy_mode` on `POST /v1/admin/tenants`, the
   CLI's `policy` and `create-tenant --policy-mode`). Null is the
   deployment's. An opening reads it in the statement it runs anyway (its
   customer's row, `FOR KEY SHARE`; the tenant's mode a subquery, not
   locked), and the conversation records its mode and its prompt as it
   opens: one opened before a change keeps its own. A customer's token
   neither reads nor sets it (403). The database checks it is one of the
   three. `/readyz` asks for the column.
4. **A cache write charged as it is billed** (after the review). Anthropic
   charges a token written to its cache apart — 1.25 times its input —
   and says how many it wrote (`cache_creation_input_tokens`); the
   benchmark's parse counts them in the prompt, not as cached. The
   service keeps them with the call's usage (`models.with_writes`,
   streamed or whole), writes them to its ledger row
   (`usage_ledger.cache_write_tokens`, 0 where none were or a provider
   does not say) and its `model.call` event, and charges them at the
   price's write rate (`price_book.cache_write_microusd_per_mtok`; none:
   as input, which is every row the book has). The review's numbers: a
   marked conversation of nine requests within five minutes was charged
   13.3% under its bill, and a turn of one step after the cache had
   lapsed 20% under — one that, marked, costs 25% more than unmarked.

**Measured** on the Mac beside v94 (a `git archive` of c999ef4),
PostgreSQL 16. The load test's stand-in provider keeps a prompt cache as
DeepSeek's does — a prefix seen before, in whole blocks (256 characters
of the request's tools and messages) — and reports what it served:

| the mock agent, stand-in 20,1 | characters a turn sent | not served from its cache, a turn | served |
|---|---|---|---|
| 4 clients, 1,200 turns, v94 | 75,197 (75,133–75,264) | 1,860 (1,857–1,866) | 97.5% |
| 4 clients, 1,200 turns, v95 | 75,112 (75,009–75,148) | 1,718 (1,675–1,758) | 97.7% |
| 16 clients, 1,600 turns, v94 | 75,145 (75,145–75,145) | 2,055 (2,048–2,061) | 97.3% |
| 16 clients, 1,600 turns, v95 | 75,100 (75,093–75,107) | 1,948 (1,944–1,952) | 97.4% |

(Medians and ranges of 3 and 2 runs, alternating; turns a second the same,
35.5 and 35.7 at 4 clients, 140.8 and 141.1 at 16.) 5–8% fewer characters
not served a turn. What v94 lost is the messages after a reordered call,
once, at the turn after it: what is left is what each request adds — the
customer's message, the model's reply and calls, the tools' answers — and
the part of a block each request ends with. On a real provider it is as
much more as its conversations run longer after such a call; the
benchmark's runs were not re-run to say how much.

Each tenant in a policy mode of its own (`--policy-mode`, 4 clients, 1,200
turns, 2 runs each):

| mode | characters a turn sent | not served, a turn | served |
|---|---|---|---|
| preload | 75,150 (75,037–75,263) | 1,718 (1,700–1,735) | 97.7% |
| preload-named | 75,892 (75,877–75,906) | 1,787 (1,777–1,798) | 97.7% |
| jit | 49,714 (49,684–49,743) | 1,726 (1,695–1,756) | 96.5% |

JIT sends a third less; what the cache does not serve is the same, since
the policy was served from it either way. (The mock agent looks nothing
up: a real model in jit sends `search_policy` calls and their answers
too.)

The load test (the mock agent, 2,000 turns, 3 runs each at 1 and 16
clients, 2 each with the database 1 ms further off; `b`: every tenant a
daily budget it does not reach), v95 as the reviews left it:

| | turns/s | server CPU ms a turn | p50/p95/p99 ms | statements a turn |
|---|---|---|---|---|
| 1 client, v94 | 195.2 (194.3–195.9) | 2.4 (2.4–2.4) | 4.7/6.4/7.1 | 10.7 |
| 1 client, v95 | 192.4 (181.7–196.2) | 2.5 (2.4–2.7) | 4.7/6.5/8.5 | 10.7 |
| 1 client, v94 b | 193.1 (192.0–193.7) | 2.4 (2.4–2.5) | 4.7/6.5/7.4 | 10.7 |
| 1 client, v95 b | 190.6 (182.6–192.1) | 2.5 (2.5–2.6) | 4.8/6.5/8.3 | 10.7 |
| 16 clients, v94 | 381.5 (345.8–408.0) | 3.4 (3.2–3.5) | 38.4/50.1/58.8 | 10.8 |
| 16 clients, v95 | 378.8 (364.9–382.7) | 3.4 (3.3–3.5) | 39.0/50.6/58.3 | 10.8 |
| 16 clients, v94 b | 373.0 (360.0–377.8) | 3.4 (3.4–3.5) | 39.4/51.1/61.1 | 10.8 |
| 16 clients, v95 b | 377.6 (367.0–381.2) | 3.4 (3.4–3.5) | 38.9/50.7/59.8 | 10.8 |
| 1 client, 1 ms off, v94 | 35.5 (35.3–35.7) | 6.7 (6.7–6.7) | 24.0/36.9/45.0 | 11.0–11.1 |
| 1 client, 1 ms off, v95 | 35.2 (35.0–35.4) | 6.9 (6.8–7.0) | 24.2/37.8/44.6 | 11.1 |
| 16 clients, 1 ms off, v94 | 410.1 (396.5–423.7) | 3.05 (3.0–3.1) | 35.0/45.8/60.2 | 10.8 |
| 16 clients, 1 ms off, v95 | 400.1 (378.8–421.4) | 3.1 (3.0–3.2) | 35.3/52.3/66.7 | 10.8 |

A turn runs the statements it ran: an opening reads its tenant's mode in
the statement it ran anyway, and a step's statement returned its message
already. At one client v95's CPU was 0.1 ms above v94's in this set, and
the same in a second set of the same runs (2.4 ms a turn for all four,
v95 191.9 turns a second where v94 192.7); the rest within each other's
ranges, on a machine in use. Every run replayed identically.

What it does not do:

- **Cache a new customer's first request past the tools.** The system
  prompt names the customer (character 203) before the policy (8,800
  characters more): her first request shares with another customer's only
  the tool schemas and those 203 characters. On the stand-in, another
  customer's first request was served 7,168 of 16,497 characters in
  preload (9,329 not), 7,168 of 8,284 in jit (1,116 not); with the
  customer named after the policy, all but 113 and 92. That is a change to
  the prompt the benchmark measured, and is left to a run of it.
- **Say what JIT does to an agent.** A tenant may choose it; the benchmark
  has never run it, so its pass rate is not known. On the stand-in its
  requests are 34% shorter (49,700 characters a turn where 75,000).
- **Know that OpenCode Go passes the marks on.** No request was sent to
  Anthropic or to OpenCode Go (the deployment's keys are not tried here):
  whether the gateway forwards `cache_control`, and what it charges for a
  cache write — its table lists no write rate, so its row has none, and a
  write is charged as input — is for the next run with a key.
- **Keep a cache warm.** Anthropic keeps a marked prefix five minutes: a
  conversation idle longer writes it again, at the write rate — a turn of
  one step after that costs 25% more marked than it would unmarked (the
  review's). Its hour-long cache, at twice the input rate a write, is not
  asked for.
- **Send OpenAI's `prompt_cache_key`**, or price Anthropic's own API: no
  model of either is in the price book. An operator who adds Anthropic's
  prices gives the row its write rate.

### With a real model

The load test runs the service's own mock agent, so that what it measures is
the service. `scripts/service_sweep.py` runs a real one: the benchmark's sweep
with the agent behind the HTTP API — the same tasks, the benchmark's simulated
customer (a second model, as in the sweep), and the task's verifier reading
the tenant's world and action log from the database
(`pasarbench/service/episodes.py`). Each episode is traced in the benchmark's
format, its steps rebuilt from the service's own records, so
`compare_cells.py` pairs it, task by task, with the sweep's recording of the
same agent.

```bash
pip install -r requirements-service.txt
python scripts/service_sweep.py --self-test
set -a; . ./.env; set +a
python scripts/service_sweep.py --model deepseek-flash --customer 3 \
  --suite generated --traps duplicate_refund_escalate,out_of_window_offer_voucher,cancel_while_processing \
  -k 3 --run-id S-dsk-flash-parts --workers 8 --compare traces/V-dsk-flash-parts/full
```

What it reports, from the service's records: the pass rates; the agent's cost
per conversation and per resolved one, from the ledger; the prompt tokens and
the cache's share; and a turn's time split three ways — the model's (the calls
the service timed), the tools' (their transactions) and the service's (the
rest of what the client waited for: HTTP, admission, the lease, the
transactions around them). Before any of it, three checks: the benchmark's own
prompt and tools in every conversation; every trace re-scored to the
service's verdict by the benchmark's tools, replaying the calls the service
ran; every tenant replayed by the service, identically. The service is
configured with the benchmark's caps — 30 model calls a conversation
(`PASAR_CONVERSATION_MAX_STEPS`), 120,000 tokens, 180 seconds a turn, 20
customer turns — so a turn stops where the episode would have; the money guard
is off, as the sweep has none; the server's process holds the agent's key and
no other. `--report` writes a finished run's report again from its traces —
nothing run, no key read.

**Measured on 2026-10-31 (RUNBOOK 1z).** 1s's 39 parts, k=3, against customer
3 on qwen3.8-flash, each agent paired by task with its own recording of
2026-10-12; the service on SQLite on a MacBook Air, eight conversations at a
time, DeepSeek over the internet from Singapore.

| agent, thinking off | passed, through the service | its recording | paired by task | the agent's $ a conversation (p95) | prompt tokens a conversation, from the cache | a turn, p50 / p95 | the service's ms of a turn, p50 / p95 |
|---|---|---|---|---|---|---|---|
| deepseek-flash | 116 of 117 (pass^3 38 of 39) | 117 of 117 | 0 tasks better, 1 worse, p=1.000 | $0.0015 ($0.0021) | 33,786, 93.6% | 2,251 / 5,507 ms | 18 / 36 |
| deepseek-v4-pro | 100 of 117 (28 of 39) | 93 of 117 | 5 better, 1 worse, p=0.219 | $0.0052 ($0.0087) | 32,450, 95.5% | 2,942 / 7,459 ms | 19 / 35 |

What it says:

1. **The service does not change what the agent does — as far as 117
   conversations each can tell.** Neither difference resolves (the sign test,
   `compare_cells.py`), and every check held, on all 234: the benchmark's own
   prompt and tool schemas; every trace re-scored by the benchmark's tools to
   the service's verdict; every tool call the two models made — 565 and 461 —
   replayed identically. Every failure is the one 1s found: the duplicate
   refund (P10), where the agent reads that the refund was paid and closes the
   case instead of passing it to a human.
2. **The model is the turn.** 99.2% and 99.3% of a turn's time was the
   model's; the tools took 0.1%; the service — HTTP, admission, the lease and
   its transactions — 18 and 19 ms at the median, under 1%: the same order as
   the 26 ms the load test measured unloaded (above, on two shared vCPUs).
3. **A conversation costs $0.0015 with deepseek-flash and $0.0052 with
   deepseek-v4-pro**, from the ledger at the price book's (peak) rates: $1.53
   and $5.23 a thousand, the simulated customer not counted — in production
   she is a person. The cache is most of the economics: v4-pro's conversations
   cost 23% more than its recording's at the same rates, nearly all of it
   because 95.5% of the prompt came from DeepSeek's cache against 97.7% then,
   with the prompt byte for byte the same; flash's share matched its
   recording's (93.6% and 93.3%), and so did its cost ($0.0015 and $0.0016).

The same kit with each task's reference solution as the agent ran all 215
tasks of the first two editions with every check holding; that run is what
found [WHAT_FAILED #67](WHAT_FAILED.md).

---

## Operating it

| variable | default | |
|---|---|---|
| `PASAR_DATABASE_URL` | `sqlite:///data/pasar.db` | `postgresql+psycopg://user:pass@host:5432/db` |
| `PASAR_ADMIN_TOKEN` | — | the operator's token; unset, `/v1/admin` answers 404 (use the CLI) |
| `PASAR_MODELS` | `mock,scripted:*` | the models a conversation may ask for |
| `PASAR_TOKEN_SECRET` | — | what customers' token keys are derived from, 32 characters at least, the same on every process (v88); unset, customers' tokens are off and API keys served as before; changed, every token key is another |
| `PASAR_TOKEN_MAX_SECONDS` | 3600 | how far ahead a customer's token may end (`exp`) |
| `PASAR_CORS_ORIGINS` | — | the storefront origins whose pages may call the API from a browser, comma-separated (`https://shop.example`); no `*`, no cookies |
| `PASAR_DEFAULT_MODEL` | `mock` | |
| `PASAR_MODELS_FILE` | — | more models (`deploy/models.example.json`); `cache_marks` marks a messages-API model's requests for its provider's cache, by default at `api.anthropic.com` (v95) |
| `PASAR_POLICY_MODE` | `preload` | how the agent is given the policy — `preload`, `preload-named` or `jit` — for a tenant with no mode of its own (`PUT /v1/policy`, v95) |
| `PASAR_MAX_CONCURRENT_TURNS` / `PASAR_THREADS` | 256 / 64 | turns at once, per process — a turn waiting on its model holds no thread (v81) — and the worker threads that run its transactions and every other handler |
| `PASAR_PROVIDER_CONCURRENCY` | 16 | model calls in flight per provider, for the deployment: each process takes its share (v82) |
| `PASAR_RATE` / `PASAR_BURST` | 10 / 40 | requests a second per tenant, and at once, for the deployment; its customers' tokens leave a quarter of the burst to its key (v90) |
| `PASAR_CUSTOMER_RATE` / `PASAR_CUSTOMER_BURST` | 2 / 20 | requests a second, and at once, of one customer on her own token, before the tenant's (v90); 0: none, and the key's quarter with it. A burst the rate refills within an hour |
| `PASAR_CUSTOMER_TURNS_HOUR` / `PASAR_CUSTOMER_TURNS_BURST` | 60 / 5 | turns an hour, and at once, of one customer on her own token (v90); 0: none. At most as many at once as an hour's |
| `PASAR_LIMITS` | `auto` | `deployment` on PostgreSQL, and on SQLite for `serve --workers N`; else `process`: each limit a process's own, as before v82 — N processes allow N times each |
| `PASAR_HEARTBEAT_SECONDS` | 5 | how often a process says it is serving; one silent for three is not counted |
| `PASAR_DB_TIMEOUT` | 10 | the longest anything waits on PostgreSQL: a statement is ended by the server at 80% of it, a connection lent is shut down past it, a new one is given 5 s; then 503, and until the database answers again every request is refused at once but for one a second that tries it (v83). Not an operator's work — making a tenant (`create-tenant`, `POST /v1/admin/tenants`), `replay`, `gc` — which takes as long as it takes |
| `PASAR_MAX_STEPS_PER_TURN` / `..._TOOL_CALLS_PER_TURN` / `PASAR_MAX_TURN_SECONDS` | 16 / 24 / 120 | a turn's caps |
| `PASAR_CONVERSATION_BUDGET_USD` | 0.50 | |
| `PASAR_CONVERSATION_MAX_STEPS` | 0 | model calls a conversation may make in all; 0 is no cap (the kit sets the benchmark's 30) |
| `PASAR_LEASE_SECONDS` | 60 | renewed every third of it while a turn runs; a dead process frees its conversation within one |
| `PASAR_IDEMPOTENCY_HOURS` | 24 | |
| `PASAR_RETENTION_DAYS` | — | days a conversation's text is kept after its last turn or its closing, for a tenant that sets no period of its own (`PUT /v1/retention`); 1 to 3650; unset, kept until erased (v89). The same on every process |
| `PASAR_RETENTION_SWEEP_SECONDS` | 3600 | how often each process sweeps for conversations past their tenant's period and erases them; 1 or more, or 0: none (`gc` does) |
| `PASAR_MAX_BODY_BYTES` | 131072 | a request's body at most, refused 413 by its length before it is read, or as it streams (v92); 0: none |
| `PASAR_STREAM_COALESCE_MS` | 0 | a streamed call's provider read at most once this many milliseconds after its step's first text (v92); 0 to 1000, 0: every piece as it comes |
| `PASAR_RELAY_SECRET` | — | what helpdesks' signing keys are derived from, 32 characters at least, the same on every process (v93); unset, no ticket is sent and a helpdesk is not set |
| `PASAR_RELAY_SECONDS` | 2 | how often each process's relay looks for tickets due; 0: none (`relay` does, from a scheduler) |
| `PASAR_RELAY_TIMEOUT` | 10 | a send to a helpdesk at most, all of it, its name's lookup too; 0.1 to 300 |
| `PASAR_RELAY_ATTEMPTS` | 24 | a ticket's sends before it is given up on (7.7 to 15.4 hours of waits); 1 to 1000 |
| `PASAR_STRICT_MONEY` | 1 | the platform's money guard |
| `PASAR_KEEP_ALIVE_SECONDS` | 75 | how long `serve` keeps an idle connection: longer than a load balancer's usual 60, so the balancer closes first (v81) |
| `PASAR_SLICE_CACHE` | 2000 | customers' slices kept per process, by the write each was read at; 0 where another system writes the world tables (Measured, v80) |
| `PASAR_HISTORY_CACHE_MB` | 64 | conversations' messages and actions kept per process as their last turn there left them, used while the conversation's counters say nothing was written since — on PostgreSQL; 0 keeps none (v85) |

Day to day: `migrate` before a new version starts (migrations are additive
first, then a release that stops using a column, then one that drops it);
`create-key` / `revoke-key` to rotate a tenant's key without downtime, and
`create-token-key` / `revoke-token-key` its customers' token key (a new key
first, the storefront signing with it, then the old one revoked); `gc`
daily for expired Idempotency-Keys (and, with no process sweeping, for the
conversations past their tenant's retention: v89); `erase-customer` when a
storefront's customer asks to be forgotten and its backend cannot call the
API — in an upgrade to v91, once every process runs it (a v90 process
erases no world, and shows an `erasing` conversation's text); `replay
<tenant>` after a deploy that
touches the tools or the policy, and after anything touches the database by
hand; the outbox relay acknowledges what it delivered. Migrating to 0008
(v94) sums the ledger with its writers waiting — 0.67 s for a million
rows here —: run it where a pause of turns that long is acceptable. Back up PostgreSQL as
usual; the world, the conversations and the ledger are all in it.

### Several processes

`serve --workers N` (or `PASAR_WORKERS`, which `deploy/compose.yaml` passes
on), or N replicas of the image on one PostgreSQL database, share every limit
but a process's own turns and threads (v82); on SQLite the workers of one
`serve` do, and separate processes on one file with `PASAR_LIMITS=deployment`. `GET /v1/admin/nodes` answers for the
process the request reached: the processes as the database has them, which
it counts, its share of each provider's calls at once, the breakers open, and
whether it hears the others at once; the metrics are
`pasar_service_nodes`, `pasar_provider_concurrency_share`,
`pasar_breaker_openings_total{by}` and `pasar_limits_errors_total{part}`, and
`python -m pasarbench.service nodes` prints the rows without the operator's
token. Migrate to 0003 before v82 starts, or as it does: until then a v82 process
keeps each limit its own and says so. Behind a pooler in transaction mode
(PgBouncer's), notifications do not reach a listener, and the processes hear
of each other at their next heartbeat. A process killed is counted 15 s more,
and its share of each provider waits that long: stop processes with SIGTERM,
as an orchestrator does, and the others take it up at once — a process
stopping waits at most 5 s for the database to hear it.

### Where its CPU goes

`GET /v1/admin/profile?seconds=30` samples the process the request reaches —
every thread, every 10 ms — and answers where its CPU went, as JSON;
`DELETE /v1/admin/profile` ends one early. `python -m pasarbench.service
profile p.json --turns N` sums it up by function and by layer, per turn, and
`--folded p.folded` writes its stacks for a flame graph (speedscope.app reads
them as they are). `scripts/load_test.py --profile p.json` profiles a load
test. It holds code locations only — never a value from a frame — and is the
operator's.

A thread is charged the CPU it used between two looks, to the calls that ran
throughout, so waiting is charged nothing and nothing is charged to a call
that did not spend it (`profiling.py` says why it cannot be the stack a thread
is found in, and [WHAT_FAILED #68](WHAT_FAILED.md) what that did). What it
costs: at the default 10 ms with 16 turns running, the sampler's own CPU was
6% of the process's, and the process did about a tenth fewer turns while it
ran; `interval_ms=50` costs less and resolves less.

### The image on Docker Hub

CI publishes the image once every job has passed (`.github/workflows/tests.yml`,
job `publish`): from a push to `main` as `latest` and `sha-<commit>`, and from
a version tag `v1.2.3` as `1.2.3` and `1.2`. Each tag holds linux/amd64 and
linux/arm64 (Apple silicon, Graviton), with an SBOM and a provenance
attestation. The amd64 image passes the smoke test first; if it fails, nothing
is pushed. The job is skipped until it is turned on, once:

1. **A token.** Docker Hub → Account settings → Personal access tokens →
   Generate new token, with access **Read & Write**, the least that can push.
   The first push creates the repository `pasarbench-service`, public or
   private as the account's default privacy says (My Hub → Settings →
   Default privacy).
2. **The repository's settings.** GitHub → the repository → Settings →
   Secrets and variables → Actions: a *variable* `DOCKERHUB_USERNAME` (the
   Docker Hub user name; it names the image, so it is not a secret) and a
   *secret* `DOCKERHUB_TOKEN` (the token; the one step that logs in is all
   that sees it). With the GitHub CLI: `gh variable set DOCKERHUB_USERNAME
   --body <name>`, then `gh secret set DOCKERHUB_TOKEN`, which asks for the
   token rather than taking it on the command line.

The Docker actions in that job are pinned to their commits, the version beside
each pin. A pull request never publishes, and neither does a fork, which has
no such variable.

---

## Not built yet, in the order they matter

Built since this list was first written: ids without a tenant-wide lock
(v79), a turn's CPU cut by three fifths (v80), turns that wait on their model
without a thread (v81), one limit for the deployment (v82), a database that
goes silent answered for (v83), one statement a step (v84), fewer reads
a turn (v85), one statement a write (v86), tokens streamed from the
provider (v87), a customer's own token (v88), retention and erasure
(v89), a customer's own limits (v90), erasing a customer's world (v91),
a body bounded before it is read (v92), an outbox relay (v93), a
relay that sends to several helpdesks at once with the ledger summed by
day (v94), and a conversation's prefix kept for its provider's cache, with
a policy mode per tenant (v95; all above).

1. **Prices by the hour.** DeepSeek's page has a peak and an off-peak rate
   (RUNBOOK 1y ran at the second); the price book holds one rate a model and a
   date, the peak, so a conversation run off-peak is charged above its bill.
   1z's figures are at the peak rate, whatever hour they ran in.
2. **A first request every customer shares, and jit scored.** The prompt
   names its customer (character 203) before the policy: a new customer's
   first request is served from a prefix cache the tools alone — on the
   load test's stand-in 9,329 of its 16,497 characters not served, where
   with the customer named after the policy, 113 (v95). And a tenant may
   choose jit, which the benchmark has never run. Both are a run of the
   benchmark first, with a model's key: the prompt moved, and jit beside
   preload.
3. **A share that follows the load.** A process's share of a provider's
   limit is fixed by how many processes there are, not by their turns (v82):
   with clients spread unevenly, one process's turns wait for slots another
   leaves idle. Slots leased from the database and renewed with the heartbeat
   would let a busy process borrow them, at a statement a lease.
4. **A stream read in fewer pieces, by default.** A streamed call reads
   every piece its provider sends as it comes (v87): at 64 streams of a
   piece every 5 ms one process could not read them in time. v92 reads a
   stream at most once an interval after its first text, if set
   (`PASAR_STREAM_COALESCE_MS`): at 25 ms, 115.8 turns a second where 99.1,
   the slowest first texts at p95 501 ms where 1,148. Off by default; an
   interval for every deployment, or reading only so many streams at once,
   is what is left — each costs some text its interval, or some customers
   their early text.
5. **A customer's budget in money.** Her limits count requests and turns
   (v90): 60 turns an hour, each up to a conversation's $0.50, can cost her
   storefront $30 of its day. Her spend, summed by day as the tenant's is
   (`spend_days`, v94), would bound it — at a row of hers the trigger
   writes a call, read in the statements a turn runs anyway.
6. **Tokens the service could not sign.** A customer's token is HS256 with a
   key the service derives (v88): whoever holds `PASAR_TOKEN_SECRET` can sign
   any customer's. Ed25519 or ES256, the storefront keeping the private half,
   would leave the service only the public one — at a dependency
   (`cryptography`) the service does not have.
