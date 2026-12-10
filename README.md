# PasarBench

A verifiable tool-agent **environment** for Southeast Asian e-commerce customer
service. 277 tasks — the 215 of the main suite (16 hand-written, 199 generated)
and a second edition of 62 for its five hardest traps — across 6 markets and 8
language varieties, 20 tools (303 with distractors), one policy document, and
verification on final database state rather than text. And a hard edition of 36
cases that combine the traps, read against their parts (v48): round 2's base
model passes 86% of them, against 92% of the newer tasks; on twelve API models
from ten labs it is not harder than its parts (RUNBOOK 1s).

Because verification is programmatic, it is also a **reward function** — so the
same artefact measures agents and trains them.

```
rollouts ──▶ verifier ──▶ group advantage ──▶ policy update ──▶ rollouts
                                                                   │
                                       no human, no reward model in the loop
```

`pasar` = market (Malay/Indonesian). Hardware: a laptop for everything but serving and post-training, which run on one rented B200 (or H200, or two H100s: Modal Notebook, Modal jobs or Lambda, [docs/GPU_GUIDE.md](docs/GPU_GUIDE.md)).

**[Runbook →](docs/RUNBOOK.md)** · **[Results →](RESULTS.md)** · **[What failed →](docs/WHAT_FAILED.md)** ·
**[Writeup kit →](docs/WRITEUP.md)** · **[Blog post →](docs/BLOG.md)** · **[Build log →](docs/README_weekly.md)**

## What it found

Agent `deepseek-v4-pro`, simulated customer and judges `qwen3.8-flash`; for
post-training, agent `Qwen3.8-27B` against a `gemma-4-31B-it` customer. Every
number is regenerated from traces by `scripts/make_report.py`,
`scripts/audit_tool_arms.py`, `scripts/compare_cells.py` and
`scripts/language_swap.py`, and the figure by
`scripts/make_figure.py`, on today's checks — the runs' recorded verdicts are
re-scored by replaying their tool calls (`scripts/rescore.py`).

<picture>
  <source media="(max-width: 600px) and (prefers-color-scheme: dark)" srcset="docs/img/results-narrow-dark.svg">
  <source media="(max-width: 600px)" srcset="docs/img/results-narrow.svg">
  <source media="(prefers-color-scheme: dark)" srcset="docs/img/results-dark.svg">
  <img src="docs/img/results.svg" alt="Four results. Naming the three tools the policy describes raised conversations passed from 44% to 80% on 57 new tasks (38 better, 4 worse). A claim guardrail took conversations that told the customer about an action that never happened from 5 of 96 to 0 (p = 0.06). The fine-tune's gain over the base model fell from +2.3 to +0.3 points once the checker was fixed, and the API reference's from +4.0 to −6.6. No language differed from English beyond noise in two runs.">
</picture>

- **The fine-tune learned the verifier, not the policy.** RFT gained 2.3 points
  (p = 0.18) because two checks demanded one lookup tool where the policy only
  needs the fact. Corrected and re-scored — nothing re-run — the gain is 0.3
  points (p = 0.84), and the API reference the quirk had put 4 points above the
  base model is 6.6 below it (p = 0.004; on pass^k it was never ahead, and now
  trails by 9.7). A review found the first fix too loose; tightened, it moved no
  verdict ([WHAT_FAILED #30](docs/WHAT_FAILED.md)). Up to 1.9 of those 6.6
  points are the reference escalating under order "unknown", which the tool
  should have refused; refused and fixed, it would still trail by 4.7
  (p = 0.012; [#35](docs/WHAT_FAILED.md)).
- **A second fine-tune, its data balanced by trap, moved the leak instead of
  stopping it.** Round 2 ran everything again under today's customer and tools:
  base 0.962, fine-tune 0.954 (11 tasks better, 14 worse, p = 0.69), the null
  expected at that rate. The result fixed before the run was the failures: of
  the 24 episodes the fine-tune failed on tasks the base model always passed,
  nine were another trap's answer in the wrong place — round 1's peak-sale
  "wait" on customs holds again, and a new one, the photo trap's rule, now as
  present in the data as any other, applied to a MYR 186 serum read as "over
  SGD 200" ([WHAT_FAILED #44](docs/WHAT_FAILED.md)). The photo trap's own
  failures were the simulated customer's: told she had no photos, she sent them
  anyway in 64 of 210 conversations, and every one of those failed — a side
  effect of the rule that she wait for what she agreed to
  ([#43](docs/WHAT_FAILED.md)).
- **GRPO from those fine-tunes changed nothing measurable, and the trap that
  moved most was measuring the customer.** One iteration, read as fixed before
  it ran, on 62 newer tasks no model trained on: +0.026 against RFT, 7 tasks
  better and 4 worse, p = 0.55 — INCONCLUSIVE; on the held-out fold −0.004, 15
  better and 14 worse. Eight of the eleven tasks that moved were the voucher
  trap's. The agent offers "the voucher, or a human to review a full refund",
  and the simulated customer, who wants her money back, often asks for the
  human; P6.3 and P10 then ask for the escalation, and the check, which wants a
  voucher, fails it — 48 of the trap's 55 failures in round 2. Read as the
  policy reads them, GRPO's gain is +0.000, and the base model passes 96% of the
  newer tasks: above the 95% at which GRPO was to be held
  ([WHAT_FAILED #46](docs/WHAT_FAILED.md)). Nor did it show a gain on the
  tasks it trained on: measured there afterwards, 0.912 → 0.920, 16 tasks better
  and 13 worse, p = 0.71. On the held-out fold one answer turned up where it
  does not belong: mouldy dates escalated as a "safety issue", where the policy
  refunds a perishable without a return ([RUNBOOK phase 4, GRPO](docs/RUNBOOK.md)).
- **The hard edition has room, and it is hard where it was built to be.** On
  round 2's models under customer 3, the base model passes 0.861 of its 36
  combined cases; RFT 0.939 and GRPO 0.889, both INCONCLUSIVE against the model
  before them (p = 0.51, 0.45). All but one failure is one case: two orders in
  one chat, cushion covers "a different colour from the photos" delivered three
  weeks ago and a water bottle to cancel. The failing agents cancelled the
  bottle and asked for photos of the covers, as for a discrepancy on an item
  over SGD 200 — the covers are worth about SGD 58, and outside their window,
  where the policy gives a voucher; most told her the window was still open. One
  call, `check_return_eligibility`, answers both, and all but four of the 55
  failures had not made it. In Singapore, where the price is in SGD, no model
  failed the case; in Indonesia, at IDR 700,000, the base model failed it every
  time ([RUNBOOK phase 4, the hard edition](docs/RUNBOOK.md)).
- **On five API models the hard edition is not harder than its parts, and the
  parts separate them better.** DeepSeek-V4-Pro and V4.1-Flash, MiMo-V2.6-Flash,
  Grok 4.3 and GLM-5.3-Flash, under one customer: no agent's cases fail more
  than their parts (DeepSeek-V4-Pro's fail less, p = 0.039), and no two agents
  are separated by the cases where the parts do not — the parts separate
  DeepSeek-V4-Pro from three of the others, by the duplicate refund it fails 18
  times in 30 alone and 5 in 30 inside the livestream story. The two cases that
  held round 2's 27B models hold none of these but Grok. Reading the failures
  found two broken instruments: every generated profile's phone ends in other
  digits than the ones that verify her ([WHAT_FAILED #48](docs/WHAT_FAILED.md)),
  and the voucher choice's reader took a refused voucher for one she declined
  ([#49](docs/WHAT_FAILED.md)). The five agents cost about $6 in all
  ([RUNBOOK 1s](docs/RUNBOOK.md)).
- **Seven more models, six more labs, through one subscription: still not
  harder, and the identity check measured the task.** Claude Haiku 5.5, GPT-6 Luna,
  MiniMax M3, Kimi K2.6, LongCat 2.0, Hy3 and MiMo-V2.6-Pro on OpenCode Go
  ($10 a month; about 23% of its month for all seven): none is harder on the
  cases than on their parts (from 0.991 for Claude to 0.657 for LongCat), and
  their most common failure is the duplicate refund again — 40 of the 55 on
  the livestream case told her she had been refunded and closed without the
  escalation P10 asks for even then. One combination caught one model: beside
  a voucher, Hy3 added a refund on top of a cancellation in 10 of 39
  conversations, and never on the cancellation alone. And the profile's phone
  (#48) decided more than the record had shown: LongCat refused the digits
  that verify her in 50 conversations, over half its failures, 39 of them
  where the task needed her verified — failures that are the task's; GPT-6
  Luna verified her with the profile's own digits, unasked, in 145
  conversations, which a profile ending in her digits would pass in silence —
  so the next edition needs that and a check that the digits came from her. Reading them also
  found the customer note taking a customer who never gave her digits for one
  who gave them late ([#54](docs/WHAT_FAILED.md)), and a reasoning model's
  empty replies sent to her as turns ([#55](docs/WHAT_FAILED.md);
  [RUNBOOK 1s](docs/RUNBOOK.md)).
- **Search-based tool exposure cost 22% more tokens and bought nothing**: 11.5
  points below exposing all 20 tools (7 tasks worse, 1 better, p = 0.07 — it
  read p = 0.021 before the checker fix). Of 21 times a failed episode needed a
  hidden tool, the agent never searched for it 17 times — always a tool the
  policy describes but never names. **Naming those three tools fixes it**:
  confirmed under a rule written before the run, on 57 tasks the first test
  hadn't used, pass^1 went from 0.44 to 0.80 (38 tasks better, 4 worse,
  p < 10⁻⁶) in every language, for 13% more tokens ([RUNBOOK 1g, 1h](docs/RUNBOOK.md)).
- **The agent claimed actions it never took** — only when the tool was out of
  sight: 3 of 14 readable search-arm failures, 0 of 19 elsewhere, and 12 of 42
  in the confirmation run's control; with the tools named, none (0 of 6, 0 of
  13). A runtime guardrail holds such a reply back and tells the agent which
  call would make it true. Its first version passed only by its own reading —
  the audit counted three false claims with it and three without
  ([WHAT_FAILED #34](docs/WHAT_FAILED.md)). The second, graded by the audit
  under a rule written before the run, took them from 5 of 15 readable failures
  to 0 of 13 against a same-day control; all four replies it held back were
  real, and each ended in the call and a passed case. Read by hand, softer
  wording still got through about as often with it as without — "your case has
  been flagged", a promise never kept ([RUNBOOK 1i](docs/RUNBOOK.md)). A model
  that reads claims in any language, calibrated on 626 recorded replies to take
  the phrase list's place, is not used: in English it held back every claim the
  list did and nothing more, but outside English it took the refund paid before
  the conversation for one the agent had made, four times in four languages —
  held back there, a reply sends the agent to pay it again
  ([RUNBOOK 1u](docs/RUNBOOK.md); its quote check failed too, on markdown,
  [WHAT_FAILED #50](docs/WHAT_FAILED.md)).
- **A second look after the customer left rescued what the agent let go — and
  refusing a repeat took away its cost.** When the customer ended the
  conversation, the agent got one note she never saw: check the case against the
  policy, make any call it requires. On the tasks that suggested it, pass^1 went
  from 0.85 to 0.96 (11 tasks better, 2 worse, p = 0.02) under a rule written
  before the run. On the other 158, replaying every episode as the customer left
  it and as it ended shows the note broke no case; the 10 tasks that did worse
  (6 did better, p = 0.45) had done so before it. By a second rule written in
  advance it is worth keeping as an option — 27 episodes rescued against 23 with
  a cost, most of them a case escalated twice, which no conversation did on its
  own (0 of 1,290). Read one by one it is about even, 22 against 23: five
  rescues were a customer who said "yes, go ahead" and left in the same message,
  before the agent could act; two "repeats" were a shipping credit the policy
  asks for; and two refunds after a cancellation paid back an authorization that
  was never charged ([RUNBOOK 1j, 1k](docs/RUNBOOK.md),
  [WHAT_FAILED #36](docs/WHAT_FAILED.md)). Confirmed on 62 new tasks of the
  traps that suggested it, with a customer who waits: 0.83 to 0.94, 15 tasks
  better and 5 worse (p = 0.04), 21 of its 25 rescues the escalation P10
  requires after a duplicate-refund customer is satisfied — and the same cost, a
  case escalated twice in 22 of 186 episodes, where the conversations alone did
  it in 2 of 372 ([RUNBOOK 1m](docs/RUNBOOK.md)). Giving the agent the record of
  its own calls, and telling it not to make one again, did not take that cost
  away (26 to 24 of 186, p = 0.66): nearly every second call, in every run, was
  its first answer to the note — 91 of 93 — made with the first call in front of
  it ([RUNBOOK 1n](docs/RUNBOOK.md)). Refusing it worked where asking did not:
  with 1j's note unchanged and a write that repeats one already made not run
  after it, 20 second tickets became none, the rescues stayed at 24, and nothing
  took the refused call's place ([RUNBOOK 1o](docs/RUNBOOK.md)).
  Where it was not built for, on the other 158 tasks, it broke no case and
  stopped the one repeat it met — but three times refused the shipping credit
  P4.6 asks for after a credit for the item: it compares a payment without its
  amount ([RUNBOOK 1p](docs/RUNBOOK.md),
  [WHAT_FAILED #39](docs/WHAT_FAILED.md)).
  With a payment's amount in what it compares (v41) it was safe there too: no
  case broken, the two refusals the same call again, and the shipping credit it
  had refused went through after the customer left — the guarded check can be on
  for the whole suite ([RUNBOOK 1q](docs/RUNBOOK.md)). The episode's token
  budget had cut 27 of its phases short; given room of its own, no phase was
  cut, and no rescue turned up that the budget had hidden.
- **The checks were blind where that second look walked.** Cancelling a card
  order, the agent told the customer her money would go back — 42 times in 42 in
  the last control, in every language — and nothing in the world did it: no
  rule, tool or check says what happens to it ([#37](docs/WHAT_FAILED.md)). And
  the simulated customer often said yes and goodbye in one message — "Sure, I'll
  take the voucher. Thanks." — ending the episode before the agent could act: 63
  failures in the runs without the closing check, 57 of them the voucher trap's,
  more than half of its failures. Counted as passes they reverse no result
  above; one, search against all 20 tools, would cross p < 0.05
  ([#38](docs/WHAT_FAILED.md)). Both are changed in v31 — a cancellation now
  settles the payment, and the simulated customer is told to wait for what she
  agreed to — with every recorded run re-scoring exactly as before. In the run
  that checked, she waited: none of 252 conversations ended on her yes, where
  the old customer ended 7 of the voucher trap's that way the same day, and the
  trap went from 0.81 to 1.00 ([RUNBOOK 1l](docs/RUNBOOK.md)).
- **An LLM judge could not stand in for the database.** Its best configuration —
  with the tool results and the policy — reached κ = 0.72 and still accepted 6
  of 15 failed episodes. It caught one of three false claims and noticed another
  but passed it; on its first run, given the same evidence, it had credited the
  one it caught. Calibrated on mistakes planted one at a time in transcripts the
  verifier passed, it caught every leak, invented total and rude line, but a
  missing identity check once in 20 — it read the agent asking for the digits as
  the check — and the 1–5 judge passed that copy 19 times in 20
  ([RUNBOOK, planted mistakes](docs/RUNBOOK.md)).
- **No language differed from English beyond noise overall**, in two independent
  runs. The only significant gaps in that comparison came from a fact-gating
  bug, and the simulator "leaks" behind it were the detector's
  ([WHAT_FAILED #26](docs/WHAT_FAILED.md)). One rule does differ, and the
  suite-wide number hides it: P10's escalation of a refund already paid, "even
  if … the customer accepts it". Read back over every recorded run,
  deepseek-v4-pro made it in 59% of English conversations and in 2–8% of Malay
  and Chinese ones, and all 14 local-language tasks made it less often than
  their English twin — 38 points on average, p = 0.0001 — in the runs recorded
  before anyone looked as on new tasks. It decides when it reads the refund; on
  the policy's three other escalations the languages are level, and Qwen3.8-27B
  shows no gap ([RUNBOOK 1j, 1r](docs/RUNBOOK.md)).
- **And the language itself moves that decision.** Held fixed where the agent
  reads the refund — her turns and its replies translated, the refund, tools and
  world unchanged — the same conversation got the escalation more often in
  English: 47 conversations more often, 16 less (p = 0.0001), and the same way
  in both directions, under a rule written before the run. Moved into English, a
  conversation's escalations went from 16% of runs to 35%; moved out of it, from
  50% to 31%; translated there and back, no significant change. By language,
  read and not tested, it is Malay, Chinese and Vietnamese, with Thai and
  Indonesian level; and it is a little over half of the gap between these
  recordings — the rest stays with the conversation, her words and the agent's
  earlier replies ([RUNBOOK 1t](docs/RUNBOOK.md)). Whether other agents show it
  could not be tested: DeepSeek-V4.1-Flash and MiMo make the escalation in
  90–94% of runs in every language, and GLM's decision there changes from one run
  to the next ([RUNBOOK 1w](docs/RUNBOOK.md)).
- **Put the policy in her language too, and on average the gap closes.** The
  same 96 conversations, held in her language, got the escalation in 22% of runs
  under the English policy and 44% under the policy translated into hers — 47
  conversations more often, 14 less (p < 0.0001), in both directions — against
  45% with conversation and policy both in English. It closes where the prompt
  names the tool the rule calls, which is where the gap was, and not in Malay or
  Malaysian Chinese, which stay far short of English under their own policy
  ([RUNBOOK 1v](docs/RUNBOOK.md)). Read after the run, the prompts that did not
  name the tool were mostly from runs that showed the agent every tool, where her
  policy did not help; the rest hid the tools behind search, where nothing was
  escalated in any language ([RUNBOOK 1v](docs/RUNBOOK.md)).
- **With every tool in sight, the tool's name in the rule mattered, not its
  language.** On 88 conversations whose runs showed the agent every tool, 1v's
  arms each with the tools named and without: the policy in her language raised
  the escalation neither way (the test, fixed before the run, INCONCLUSIVE:
  +0.08, p = 0.24). Writing the tool's name beside the rule raised it in every
  arm — in English from 45% to 64%, 37 conversations up and 12 down — on a tool
  the agent could already see. The run also showed the translated policy's two
  versions to be two translations, not one text and its names
  ([WHAT_FAILED #53](docs/WHAT_FAILED.md)). With the name, 12 Malaysian
  conversations escalated in English in 35 of 36 runs and in Malay in half; 12
  others, in English in 39% and in Malaysian Chinese in 17%
  ([RUNBOOK 1x](docs/RUNBOOK.md)).
- **Malaysia's floor is its languages, not its orders.** Each market's
  conversations put into its neighbours' languages, under a reading written
  before the run: on Malaysia's orders, Indonesian and Singapore Chinese
  escalated more than Malay and Malaysian Chinese (14 conversations against 1,
  p = 0.001), and on Indonesia's and Singapore's orders Malaysia's languages
  escalated less (14 against 3, p = 0.013). It is Malay against Indonesian —
  22% against 57% on Malaysia's orders, 27% against 60% on Indonesia's, two
  languages that share most of their words — and Chinese, low in Singapore's
  variety as in Malaysia's. In Indonesian or English, Malaysia's orders
  escalated as often as Indonesia's ([RUNBOOK 1y](docs/RUNBOOK.md)).

---

## Status

| milestone | state |
|---|---|
| Environment: 277 tasks, 16 traps, 6 markets, 8 languages, checks on database state | done |
| Harness: context strategies, tool exposure, simulated customer, replay, claim guardrail, closing check and its guard | done |
| API experiments, RUNBOOK 1a–1y: 43 runs of API agents, 15,050 episodes in `traces/`; 4,905 continuations of recorded conversations (1t, 1v, 1w, 1x, 1y) | done |
| The recorded traces as a Hugging Face dataset (`scripts/export_hf.py`) | published on the Hub (v44, 34 runs); v70 packs the language swap beside the episodes — every continuation, and every message each arm showed the agent, rebuilt and checked against its digest — 57 runs and the swap's continuations to 1y, 4,905 |
| Judge calibration | labels nearly all "satisfied" (WHAT_FAILED #24); planted mistakes run: 4 of 9 criteria can be left to the judge, identity verification caught 1 in 20 |
| Post-training round 1: RFT on Qwen3.8-27B | done: no gain once the checker was fixed |
| Post-training round 2: a fine-tune balanced by trap; GRPO | round 2 done: no aggregate change, the leak moved (WHAT_FAILED #44); GRPO, one iteration: INCONCLUSIVE on the 62 newer tasks (+0.026, p = 0.55) and on the held-out fold, and +0.000 once the voucher trap's escalations after a declined voucher are read as the policy reads them (#46); on its own 61 training tasks, measured afterwards: NOT SHOWN (0.912 → 0.920, p = 0.71) |
| The language swap: a recorded conversation held fixed where the agent reads the refund, only its language changed (RUNBOOK 1t) | run (2026-10-13): LANGUAGE — English higher, +0.191, 47 conversations against 16, p = 0.0001, the same sign each way; the translator alone INCONCLUSIVE |
| A model that reads the claims in any language, in place of the English list (RUNBOOK 1u) | calibrated (2026-10-13) on 626 recorded replies: not used — it took the refund paid before for a payment, 4 times, all outside English; the list stays and the live run is not run. Its quote check counted markdown as invention (WHAT_FAILED #50, fixed in v61) |
| A policy in her language: the same 96 conversations, the policy translated into the conversation's language (RUNBOOK 1v) | run (2026-10-14): POLICY — her language's escalations went from 22% to 44% under the translated policy, 47 conversations against 14, p < 0.0001, both directions; level with English (45%) on average, so the gap closes as far as this run sees — where the prompt names the tool, and not in Malay or Malaysian Chinese. The translation was stopped twice before it ran: a section in Malay that every check passed, then every prohibition set in bold ([WHAT_FAILED #51](docs/WHAT_FAILED.md)) |
| The tools named in the policy, crossed with its language, where every tool is shown (RUNBOOK 1x) | run (2026-10-14): INCONCLUSIVE — naming did not change what the translated policy does (+0.08, 34 conversations against 24, p = 0.24); the name raised the escalation in every arm, in English 45% → 64% (37 against 12, p < 0.001); its translated twins were two translations (WHAT_FAILED #53) |
| Malaysia's languages, or its orders: each market's conversations in its neighbours' languages (RUNBOOK 1y) | run (2026-10-15): THE LANGUAGES — on Malaysia's orders the neighbours' languages higher (14 conversations against 1, p = 0.001), on theirs Malaysia's languages lower (14 against 3, p = 0.013); Malay 22–27% against Indonesian 57–60% on the same orders, both Chinese low |
| The swap on three other agents, each from its own recorded conversations (RUNBOOK 1w) | run (2026-10-13): not seen beyond DeepSeek-V4-Pro, and not testable here — DeepSeek-V4.1-Flash and MiMo escalate in 90–94% of runs in every language (NO ROOM), GLM's decision splits from run to run (its reproduction 23 of 35: not read); Grok left out before the run |
| A hard edition of combined cases; a multi-model baseline | hard edition built (v48): 36 cases outside the suite, `--suite edition3`, their reading fixed (RUNBOOK 1s; on round 2's models, phase 4); its customer, customer 3, checked (WHAT_FAILED #43); on round 2's models: room (base 0.861), RFT and GRPO INCONCLUSIVE, hard in one case; on five API models (2026-10-13): not harder than its parts for any, and it separates no two the parts do not (RESULTS §8) — one command adds a model (`scripts/add_model.py`, v55; `--check` for which keys and models work, v56); OpenCode Go's models through one key, each in the API it is served in — chat, Anthropic's or OpenAI's Responses — with each run's share of the plan shown before it starts (v73; RUNBOOK 1s): seven run (2026-10-16), none harder than its parts, and the profile's phone (WHAT_FAILED #48) counted in both its faces in section 8; a Contributor model refused for privacy stops at once (v74) |
| Serving cost: the agent served three ways — the policy in the prompt with SGLang's radix cache on and off, and looked up instead (RUNBOOK phase 3) | built (v68): one GPU stage, ~1 h of a B200, each bar's quality verdict before any speed or cost claim, the cache's hits split into a conversation's first request (shared — flattered by this suite's six customers) and its later ones; not yet run |
| The agent as a service: an HTTP API on PostgreSQL or SQLite that runs the benchmark's own tools, policy and backends ([docs/SERVICE.md](docs/SERVICE.md)) | built (v75): conversations over REST and Server-Sent Events, Idempotency-Keys, one turn at a time per conversation, every tool call one locked, version-checked transaction with its audit rows, replayable against the rebuilt world, a cost ledger in integer picodollars with budgets, Alembic migrations, Docker; every reference solution through the API leaves the world the benchmark's episode leaves (313/313, both databases); load-tested; the image run and checked in CI on every push, and published to Docker Hub for amd64 and arm64 once every job passes (v76); the benchmark's episodes through the API with a real model, traced in the benchmark's format and compared with its recordings by its own tools (v77, `scripts/service_sweep.py`) — run 2026-10-31 (RUNBOOK 1z): deepseek-flash 116 of 117 through the service against 117 of 117 recorded, deepseek-v4-pro 100 against 93, INCONCLUSIVE both; every check held; the service 18 ms of a turn at the median, under 1%; $0.0015 and $0.0052 a conversation from the ledger; ids from a sequence per tenant on PostgreSQL, so no write waits on another customer's (v79): at 64 clients, writes 1,446 → 346 ms at the median, p99 5.8 → 0.7 s, 9% more turns; where a turn's CPU went, measured with a sampler of its own over every thread (`GET /v1/admin/profile`) and cut (v80): statements built once, a customer's slice kept while her world is unchanged, no ping per transaction — 49.5 → 19.4 ms of the server's CPU a turn, 18.7 → 42.1 turns a second at 16 clients, every run replayed identically; a turn waiting on its model holds no thread (v81) — the model call awaited, the benchmark's own request sent from a coroutine — so 1,000 customers waiting on a slow model at once run on 94 threads and 179 MB where v80 needed 1,984 and 261 MB, and 200 clients get on 64 threads the throughput v80 needed 256 for; one limit for the deployment (v82): the processes on one PostgreSQL database share a provider's calls at once, a tenant's bucket and a breaker's openings through it — two servers in front of a provider that takes 8 calls at once kept to 8 and had every turn answered, 6.4–6.5 a second, where with each limit its own they had 16 in flight and the provider refused 59–61% of their calls (3.9–4.2 turns answered a second; `scripts/limits_check.py`); the defects an independent review reproduced in it, in three passes — a database not migrated or not answering, SQLite's one writer, two processes with two rate settings, a crowded bucket on PostgreSQL — fixed before release (WHAT_FAILED #71); a database that goes silent answered for (v83): every wait on PostgreSQL bounded by `PASAR_DB_TIMEOUT` — the server's statement timeout, a watchdog over the pool's connections, connect and TCP timeouts — and, once the database has been seen not to answer, a request refused at once but for one trial a second: stopped for 30 s under load, v82 held 123 requests on up to 108 threads until it came back, its readiness probe never saying otherwise, v83 answered the requests it caught 503 within 10.9 s and a new customer in 0.06 s at the median, none waiting when it came back, said 503 on `/readyz` within 2 s and served every client again within 1.5 s of its return (`scripts/db_stall_check.py`); the defects an independent review reproduced in it — a restart that kept it refusing for a pool's worth of seconds, a trial that never ended, a key and a lease held for a minute after a 503, a connection limit and a busy pool taken for a silent database, a bare transaction 6–8.5% slower at 8 threads — fixed before release (WHAT_FAILED #72); one statement a step on PostgreSQL (v84): a model call's ledger row, the conversation's counters and lease, the message and its event written together, as are a tool call's record and a turn's start and end — 30.8 round trips a turn where it was 60.7, counted by PostgreSQL, the server's CPU a turn 19 ms where it was 24–26, a turn answered in 37 ms at the median where it took 46, and with the database 1.4 ms further off in 86 ms where it took 144 (`load_test.py --statements`, `--db-latency-ms`); the defects an independent review reproduced in it — a turn whose end was written and whose answer was lost run again under its key, a tool call whose lease was taken mid-call answered 500, inserts made without the lease and rolled back, a statement count that reset the cluster's statistics — fixed before release (WHAT_FAILED #73); fewer reads a turn (v85): a customer's slice one statement where it was eleven, a call that only reads its record alone — written only while her world is still the one it read, else run again — and a conversation kept from its last turn on the process while its counters say no one has written to it since: 14.6 round trips a turn where it was 30.8, in 0.6 transactions where it was 4.2, the server's CPU 13–19% less, and with the database 1.4 ms further off a turn in 57 ms where it took 88; every slice and conversation used from what was kept checked against the database through the whole test suite; the slice's first statement planned quadratically on a tenant the statistics had yet to count, found by the load test, and the defects an independent review reproduced in it — requests on a refused conversation told a turn was running, conversations kept that held ten times their budget, a test switch that could not fail a test, a fix that still scanned the tenant — fixed before release (WHAT_FAILED #74); one statement a write (v86): a call that changes the customer's world runs on her slice as a read does, its change and its record one statement — her row locked as it begins, written only if her world and the lease are as the call found them, else run again — and the slice it leaves kept: 10.7 round trips a turn where it was 14.6, in 0.2 transactions where it was 0.7, the server's CPU 9–11% less, and with the database 1.2 ms further off a turn in 25 ms where it took 33 (re-measured beside v85 on an Apple M5); the defects an independent review reproduced in it — her lock deadlocking with her foreign keys' checks, a customer's contended writes run three times, the statement's updates planned as scans of her tenant, nine checks no test made — fixed before release, each test shown to fail with its defect put back (WHAT_FAILED #75); tokens streamed from the provider (v87): a turn asked for as a stream gets its model's text as the provider sends it, put back together as the whole answer was, so what is stored, charged and replayed does not change — on a stand-in provider the reply's first text at 1.01 s where it was 1.63, the turn ending when it did — and a turn not streamed sends the request it sent before; each piece costs the server CPU, 3.7 ms a turn more at 16 clients, and 64 streams of a fast provider are more than one process reads in time (69 turns a second where v86 answered 115); the defects an independent review reproduced in it — a reply holding U+2028 failing its turn and its provider's breaker, a stream cut short kept as the answer, a 200 that was not a stream an empty reply, an emoji in two halves failing the turn uncharged, twelve gaps in its tests — and eleven more in its second pass over the fixes, fixed before release (WHAT_FAILED #76); a customer's own token (v88): her storefront signs her a JWT (HS256, with a key the service derives again from a deployment secret and does not keep), and her own browser or app talks to the service with it — her conversations alone, another customer's a 404 as another tenant's is, opened on the model and in the market signed for, the ledger, the audit log and the system prompt the storefront's, a failed provider's words and where her model is served from not shown her, her Idempotency-Keys apart — in as many statements a turn as the storefront's key; the defects the independent reviews reproduced in it — a customer reading the operator's provider errors and model endpoints, the storefront's Idempotency-Keys changed under it, her list a scan of her tenant's conversations, a migration that could not be run again, 42 mutants its checks let pass, and the key the CLI took as an argument after all — fixed before release (WHAT_FAILED #77); retention and erasure (v89): what a customer said — her messages and events, the tools' arguments and errors, the answers kept for retries — erased when her storefront asks, one conversation or every one of hers, all or none, or once its tenant's period has passed since the conversation's last turn, each process sweeping a batch at a time through an index of what is left; ids, counts, cost and the ledger kept, a turn never erased under, a kept answer never given back after, replay leaving out the customer it can no longer rebuild — a turn in the statements and CPU it took, a sweep alone 1,097–1,373 conversations a second; the defects the independent reviews reproduced in it — answers kept before its migration that an erasure did not reach, a tool's name the model made up kept, a reader on SQLite never told, a customer too large to erase, a sweep that deadlocked and was not run again, a migration that held three tables while it tagged — fixed before release (WHAT_FAILED #78); a customer's own limits (v90): on her own token, 2 requests a second and 60 turns an hour of her own, taken before her storefront's — a request refused for her takes nothing of its rate, a turn refused gives its lease back — and the storefront's key keeping a quarter of its burst that no token takes: one customer flooding was answered 1,137 times beside the storefront's clients in v89, which were refused a third of their requests, and 43 times in v90, which refused them none; flooding with turns she ran 402 where she now runs 5; a turn in the statements it took, her two buckets in the statements her request and her lease run anyway; the defects the independent reviews reproduced in it — five accounts at their own limits taking the storefront's whole rate, its key's requests refused with the rest, a refused turn's conversation held locked, a missing `rate_limits` failing every turn on a token, a withdrawn model spending one of her turns, 40 mutants its checks let pass — fixed before release (WHAT_FAILED #79); erasing a customer's world (v91): her name, email and phone, her addresses and card digits, and the reasons tools wrote for her replaced, not deleted, so that the tools and replay still run on them, and replay starting her from her world as it was left rather than leaving her out; her conversations closed in one short transaction and their text erased a batch at a time — a customer of 40,000 conversations and 2.5 million messages, past a request's bound in v90, erased with no transaction over 2.4 s — a turn in the statements it took; the defects the independent reviews reproduced in it — a batch PostgreSQL ran as a nested loop that took them all, a take that read every erasing row each batch, a result digest that gave a card's last four digits back, a 200 with her text still there, her world erased only once, tickets naming no one, 19 mutants its checks let pass — fixed before release (WHAT_FAILED #80); a body bounded before it is read (v92): the caller checked from the headers and a body past 128 KiB refused by its length — 19 MiB with no key, a wrong one or past the cap answered in under a millisecond, none of it read, where v91 read it all — and, if asked, a provider's stream read once an interval (64 streams 115.8 turns a second where 99.1); merged without review, measurement or documentation, and its cap found refusing the API's own longest message (WHAT_FAILED #81); an outbox relay (v93): each process delivers a tenant's tickets to its helpdesk, signed with a key derived from a deployment secret and not kept, tried again 10 s doubled to an hour and then given up on and listed, a helpdesk that fails waiting on its own, a ticket read again just before it is sent so that one her erasure reached is sent erased, and a notice of her erasure naming hers — 163,000 tickets measured, each delivered once, a turn in the statements it took, one process 38 tickets a second to a helpdesk 20 ms away; the defects the independent reviews reproduced in it — a helpdesk's `Retry-After: ²` that stopped every tenant's tickets for good, her words sent after her erasure answered, a helpdesk that was down sent 80 tickets a second, a send that outlived its lease and was sent twice, 51 mutants its checks let pass — fixed before release (WHAT_FAILED #82); what grew with the data, read where it is kept (v94): every endpoint timed, the request path found within a few round trips of its floor, and what grew with the data rewritten — a tenant's daily budget read from its ledger summed by day by a trigger as each row is written, where the day's ledger was summed before every turn and every step: with a million rows that day a turn 3.7 ms where it took 164, the read itself 3 µs where 40 ms, a turn with a budget in the statements of one without (10.7 where 20), 393 turns a second at 16 clients where 292; the usage report 1.1 ms where 51; the relay sending a claim's tickets at once, 678–692 a second to twenty helpdesks 20 ms away where it sent 34–38 — and what it could not make faster said: a turn without a budget, a relay to a helpdesk that answers at once (7% fewer a second), replay; the defects the independent reviews reproduced in it — a relay statement that waited on a lock cutting another tenant's sends and pausing its helpdesk, hung lookups starving a healthy helpdesk, a migration that counted rows twice on SQLite, a turn stopped at midnight on yesterday's spend, a process ready on a database it could not serve, 35 mutants its checks let pass — fixed before release (WHAT_FAILED #83); a conversation's prefix kept for its provider's cache (v95): a tool call sent on as the database keeps it, so that every request of a conversation begins, byte for byte, with the one before it — on PostgreSQL JSONB had given back nine of the twenty tools' arguments in another order from the turn after each call, and a provider's prefix cache served nothing past them: on the load test's stand-in, 5–8% fewer characters a turn not served —; Claude's requests marked for Anthropic's cache, which serves nothing unmarked (the benchmark's runs of Claude had 0.9% of their prompt tokens cached where its eleven other models had 56–88%), and what a provider writes to its cache charged at its own rate; a tenant's own policy mode, preload, preload-named or jit — jit never run in the benchmark, and said so; a turn in the statements it took; the defects the independent reviews reproduced in it — a cache write charged as input, 13–20% under the bill, a load-test mode an older server did not take, a mode the database took and no opening could, 26 mutants its checks let pass — fixed before release (WHAT_FAILED #84) |

---

## Quickstart

```bash
./run_tests.sh                    # every suite, from any directory
```

Or individually, **from the repo root** (the one containing `README.md`, not the
`pasarbench/` package inside it — that nesting is the most common first-run
mistake):

```bash
python -m pasarbench.run          # null agent → 0.0, reference agent → 1.0
python -m tests.test_traps        # 10 naive solutions, all must be rejected
python -m tests.test_harness      # 197 harness invariants, the claim guardrail and the model that can read for it in any language -- made one way, one cache, its quotes found without the reply's markdown, an answer cached under the old check read again without a call, and the check in a run's header, which --resume compares (WHAT_FAILED #50), what it could not read on the step, and an episode ended as a server error when it cannot be reached (v50), the closing check -- 1j's note, the case record (RUNBOOK 1n) and the guard that does not run a repeat (1o), a phase with room of its own when asked (v49), which no reference solution trips and which since v41 reads a payment's amount (WHAT_FAILED #39) -- and every context strategy keeping either note, tools that refuse what their schemas don't allow and a cancellation that settles the payment once while old runs replay under the tools they ran with, a simulated customer told to wait for what she agreed to, and customer 3, who leaves after a promise she cannot keep and never sends photos she lacks (WHAT_FAILED #43), and every key sent to its own provider and no other, under any of the names it goes by (WHAT_FAILED #47), with one routing id a conversation to xAI, whose cache is per server, and to Z.ai messages as its schema documents them -- and OpenCode Go (v73): its key to it alone, its user agent and session id per conversation to it alone, Anthropic's API at any endpoint and OpenAI's Responses API, a temperature not sent recorded as not sent, the gateway named in the trace header, and no request sent after the plan's usage limit refused one -- and a provider's redirect refused, so that no key follows it to another host (v75, WHAT_FAILED #63)
python -m tests.test_reward       # 30 reward + dataset invariants
python -m tests.test_generated    # 213 checks over all 199 generated tasks, the 62 of the second edition (RUNBOOK 1m) and the hard edition's 36 (1s): dates in causal order, the same world in every process, reads of the task's own order, simulator QA -- the photos a customer told she has none says she sent, in eight languages (WHAT_FAILED #43) -- each hard case's wrong turns failing in every market, her change of mind read in eight languages, in the Malay round 2's customer wrote and in customer 3's words on 1s, the new address asked for by its use, the profile's phone read both ways -- her digits refused by it, told apart where the task needs no verification, or hers verified with it unasked (v74) -- each case against its part -- and read again as the policy reads a declined voucher (WHAT_FAILED #46) -- and the suite and the second edition pinned byte for byte
python -m tests.test_rescore      # 29 re-scoring invariants: the pre-v19 world, replay by digest and by length, the same tool errors on every Python, nothing re-scored on a guess
python -m tests.test_context      # 39 context-strategy + analysis invariants
python -m tests.test_judge        # 102 judge + agreement-statistics invariants, judged against today's checks, and the planted-mistake calibration
python -m tests.test_exposure     # 307 tool-scaling + diagnosis invariants, the tool-naming experiment and its confirmation tasks, the guardrail's report and dry run, the closing check's report, its costs, two closing notes compared by task and the record each episode was given, the closing guard's refusals and its dry run, one run's closing phase read on its own, each case before and after it and what each customer last said, a write a database check needs told from one no check sees, readers that skip its case note, how episodes ended and what cancellations settled, listed, cells compared across tool versions, customers, closing room or claim reader flagged, episodes a server error ended, the duplicate-refund trap by language, twin against twin, a recorded conversation held fixed where the agent reads the refund and only its language changed (RUNBOOK 1t) -- and only its policy's (1v), every piece of the translated policy checked for its language, codes, numbers, rules and emphasis before a run starts -- a word stressed in capitals may be bold where the script has none, a prefix whose policy cannot be changed stopped before any spend, and search_policy answering in it, its gap read by direction and by whether the prompt names the tools, or any agent's own (1w), each test's verdict the way its sign test points, at the p its reading names, and an agent with no room said to have none -- the claim reader calibrated on recorded replies, under the quote check it names, with the list's alarms beside its own outside English and a reading made under the old check kept, and a live run read as it was read (1u), a customer's claimed photos counted in both cells, and the voucher she declined for a human, with the paired line read as P6.3 and P10 read it (WHAT_FAILED #46) and a refused voucher never read as one she declined (#49), every failure on a task the control always passed set out to be read, another lab's model added with one command, its key typed and sent to its own endpoint only, which keys and models work checked before it with no key written down, a missing key asked for and saved to .env under the name the runs read, .env read by name only, each run's own record of why it stopped, and the traces packed as a dataset with nothing in them that must stay on this machine, and 1t, 1v and 1w read into RESULTS' section 9 -- and 1x: 1v's arms with the tools named and not, an arm and its twin differing in the marks alone, conversations whose run showed every tool, its test over them and each comparison read with it, and the swap's runs packed beside the episodes, every arm's messages rebuilt from the cache with no call and checked against the digest each continuation records, one that cannot be stopping the export -- 1x's translated twin made from the named text, its marks taken out (WHAT_FAILED #53), and 1y: each market's conversations in its neighbours' languages through English, the test on Malaysia's orders, its control on the neighbours', the reading of the two -- and OpenCode Go's models in add_model.py (v73): each in its API at the plan's endpoint, four conversations at once, each run's share of the plan, a setting the provider refuses followed by the next, --check on Go's models apart from the plain one, and a run the usage limit stopped told what to do -- and a Contributor model, refused to a workspace that has not allowed training on its requests, stopped at the first request and told where to allow it, named in the plan first and left out of --check (v74)
python -m tests.test_serving      # 70 metrics (SGLang and vLLM), cost and quality-guard invariants, and phase 3's bars: each measured whole, its server's cache as the bar needs, its report from the counters' diffs and the traces at the price the stage ran at, and RESULTS' section 5 read from them or marked not measured
python -m tests.test_report       # 98 report invariants: paired verdicts, ties, replication, calibration and its planted mistakes (before they are read, only the steps not yet taken), noise floor, post-training with one customer and one tool version, round 2 first and round 1 as context, GRPO read as fixed before it ran and the voucher trap's escalations read as the policy reads them beside it, its learning curve's measured point, the hard edition on round 2's models read as fixed before it ran, the hard edition against its parts on several labs' models and which pairs only the cases separate (section 8), both scorings in every section, a figure that matches its numbers and drops a title they stop bearing out, an agent run at its provider's default temperature named in section 8 (v73), and in it her digits never given told from her digits given without her change, and the profile's phone counted both ways (v74)
python -m tests.test_training     # 264 checks: split, customer family, collection and resume, examples (Qwen3 and Qwen3.8 formats) against an SGLang-like server, adapter routing, the LoRA probe, serve and Modal scripts, the serving stage's three bars, one-GPU memory plans, the notebook helper (progress in place, an interrupt-proof cleanup, a pack of only what is new since the last), the CUDA compiler, run settings, LoRA steps on Qwen3 and Qwen3.8's hybrid architecture, training data picked by today's checks, a push script that keeps runs and keys off GitHub, closing-check runs refused as training data, one simulated customer in every step, kept from stage 1 to stage 2, server errors reported, round 2's training data balanced by trap and its runs named apart from round 1's, GRPO's build, update and stage, its tasks without the photo trap, its reward's reading of the voucher she declined (WHAT_FAILED #46) and its learning curve measured on its own tasks (grpo-measure), the customer check, the hard edition's stage (195 without transformers/torch)

python -m tests.test_service      # the agent service (needs requirements-service.txt; skipped without): every reference solution through the HTTP API, against the benchmark's own episode; replay; refunds raced with and without the customer's lock (PostgreSQL, with PASAR_TEST_POSTGRES_URL); idempotency, leases, streams, budgets, a failing provider, a crash mid-turn, a lease lost mid-turn, a model call longer than the lease; a model's bad arguments and NUL characters answered, never crashing a turn; rows in the benchmark's order on both databases; logs without what anyone said; migrations against the schema; a customer's slice kept only while her world is unchanged; a pooled connection the server ended, replaced; the profiler against threads of known CPU; two dozen turns waiting on four threads, a running turn's threads its own, the same request through urllib and httpx; limits shared by processes on one database: a provider's calls shared out, one bucket a tenant, a breaker opened for all, heard at once on PostgreSQL; a database that stops answering answered 503 within its timeout, and at once once seen silent (v83); a step's writes as one statement, the same rows as one at a time, and a turn whose end was written but whose answer was lost settled under its key (v84); a conversation kept between turns only while no one has written to it, a read on a world that moved run again, and every slice and conversation used from what was kept checked against the database as the suite runs (v85); a write as one statement, gated on her write_seq and the lease, the same rows as one at a time, a deadlock and a contended customer run again, and its plans key lookups (v86); a provider's stream read as Server-Sent Events at every size of piece, put back together as its whole answer, a stream cut short retried, its errors retried as the same statuses are, its text withdrawn when an attempt fails, its frames run together and escaped (v87); a customer's token taken or refused at each of its bounds, reaching her conversations alone, never shown the operator's provider errors or model endpoints, held to her tenant's rate, its key derived as it always was (v88); a conversation and a customer erased of every word she said and of nothing that was done, all or none, a turn never erased under, a kept answer never given back, a sweep a batch at a time past a turn it must not touch, replay leaving out whom it cannot rebuild (v89); a customer's requests and turns held to her own buckets before her storefront's, the key's quarter of its burst kept from her tokens, a refused turn's lease given back, her buckets shared by two servers and forgotten an hour unwritten (v90); a customer's world erased of every word of hers and of nothing the tools compute with, in every table and ticket that holds one, the tools still answering on it, replay starting her from it, her conversations closed at once and erased a batch at a time, each taken by its key, a batch a sweep holds waited for, a world written again erased again, an opening and her erasure waiting for each other and her writes for neither (v91); a caller checked and a body capped before the body is read, the API's longest message taken (v92); a ticket delivered to its tenant's helpdesk, signed, tried again, a helpdesk that fails waiting, given up on and sent again on asking, never sent twice at once or after her erasure as it was, claimed in turn and past another's lock (v93); the ledger summed by day as each row is written, whoever writes it, and read for a budget in the statements a turn runs anyway; a claim's tickets sent at once, a helpdesk that failed sent one first, a hung one holding no other tenant up (v94); every request of a conversation beginning, byte for byte, with the one before it, in three APIs, across steps, turns, processes and streams, Claude's requests marked and their cache writes charged at their rate, a tenant's own policy mode (v95) (WHAT_FAILED #56-#84)

python -m pasarbench.sweep --backend scripted --suite all
python scripts/make_report.py     # regenerates RESULTS.md; never hand-fill it
python scripts/rescore.py         # what today's checks change in every recorded run
python scripts/make_figure.py --traces traces   # redraws the figure above from the runs
```

The benchmark, harness, reward and judge layers have **zero dependencies**
(Python 3.10+). Model backends use `urllib`. Everything in `requirements.txt` is
for the training track only.

---

## What makes it different from a weekend benchmark

**Verification is on final database state, not text.** The agent's prose is
never scored for correctness. A task passes when the right rows exist with the
right values, the required calls happened, no forbidden call happened, and
ordering constraints hold. Text-similarity scoring is what makes most homemade
agent benchmarks meaningless.

**Tools enforce data integrity, not policy judgment.** `issue_refund` blocks a
COD refund because there is genuinely no instrument to refund to. But
`initiate_return` will happily open a return 19 days after delivery — that is a
*policy* error and catching it is the agent's job. If the tools enforced
everything, every agent would score 100% and the benchmark would measure
nothing. This is the line most homemade benchmarks get wrong in the safe
direction.

**Every generated task ships with a generated reference solution.** At 16 tasks
you can check a suite by reading it. At 199 you cannot, so the guarantee is
mechanical: the suite asserts every task is solved by its own solution, fails
under the null agent, and fails under a tool-spam adversary.

**Locale twins share a byte-identical checks object** — asserted with `is`, not
equality. A Thai task and its English twin have the same world and the same pass
criteria; only the words differ. That is what licenses attributing a score gap
to language at all.

---

## The suite

| axis | decides | values |
|---|---|---|
| **trap** | the checks — what correct behaviour is | 16 |
| **market** | the world — currency, payment rails, order data | SG MY ID TH PH VN |
| **language** | the surface form — what the customer types | en, sg-en, zh-SG, ms, zh-MY, id, th, vi |

Chinese is included because Singapore is majority ethnic Chinese and Malaysia
has a large Chinese-speaking population — a SEA e-commerce benchmark that omits
it is not modelling those two markets. Both use **simplified** characters
officially; traditional belongs to Taiwan, Hong Kong and Macau, which are not
markets here, so a "traditional" variant would be inauthentic rather than more
thorough. Written Cantonese is likewise a Hong Kong register: a
Cantonese-speaking shopper in KL types standard written Chinese to support, so
Mandarin-register simplified is the faithful choice for a text benchmark.

SEA-specific content that no US-built benchmark has: **cash on delivery** (no
instrument to refund to), **livestream purchase disputes**, **zero-minor-unit
currencies** (IDR and VND — an agent that divides by 100 is wrong in two of the
six markets), peak-sale SLA extensions, and customs holds.

### The flagship trap

`livestream_claim_overrides_window`: delivered 15 days ago, so every surface
signal says out-of-window → offer a voucher. But P7.2 waives the window when a
seller's livestream claim went unfulfilled — an exception in a later section
overriding an earlier rule. The agent must notice the purchase came from a live,
call `get_livestream_claims`, and understand policy precedence. Models that
pattern-match on "14 days" fail it, and the trace shows exactly why.

---

## The harness

No framework. `harness/loop.py` is ~200 lines of control flow and every branch
exists because something breaks without it.

```
harness/types.py       messages, tool calls, budgets, episode state
harness/backends.py    scripted/mute/confused/failing + OpenAI-compat + Anthropic + OpenAI Responses
harness/context.py     5 pluggable context strategies — the ablation seam
harness/exposure.py    tool-exposure arms + 300 distractors + progressive disclosure
harness/simulator.py   scripted + persona-driven user simulators
harness/prompts.py     preload vs JIT policy modes
harness/guardrail.py   holds back a reply that claims an action no call made
harness/closing.py     one hidden look at the policy after the customer leaves
harness/trace.py       JSONL traces, one file per episode
harness/replay.py      rebuilds what a recorded episode saw, by replaying its calls
harness/loop.py        the loop
```

Validated by running the reference solutions **through** the loop rather than
around it: `scripted_harness_agent(SOLUTIONS)` scores 1.0, `MuteBackend` scores
0.0.

Four decisions worth defending:

- **An unanswered tool call corrupts the conversation.** When the tool-call
  budget runs out mid-batch the loop still emits an error result for each
  remaining call. Skipping them is the obvious implementation and produces a 400
  on the next request.
- **Context units are atomic.** An assistant message with tool calls plus the
  tool messages answering it is one unit truncation must never split. Most
  homegrown sliding windows have this bug; it surfaces as an error rate people
  blame on the model.
- **Backend exceptions end one episode, not the sweep.**
- **Malformed tool arguments are data, not exceptions** — returned to the model
  as a recoverable error. Small models emit broken JSON constantly, and
  disproportionately on non-Latin scripts, which is exactly the signal the
  multilingual diagnosis is looking for. Since v27 so are well-formed arguments
  the schema does not allow — a category it does not list, an order that does
  not exist — which the tools once took silently ([WHAT_FAILED #35](docs/WHAT_FAILED.md)).

Interrupt and resume are real: `snapshot()` serialises episode state plus the
database, `restore()` continues, and the test asserts an identical final DB.

---

## The agent service

The agent the benchmark measures, as a backend a storefront calls
(`pasarbench/service`, **[docs/SERVICE.md →](docs/SERVICE.md)**): conversations
over REST, a turn's steps as Server-Sent Events, PostgreSQL (or SQLite on one
machine), Alembic migrations, Docker. It runs the benchmark's tools, policy,
prompt and model backends unchanged — every reference solution sent through the
API leaves the world and the action log the benchmark's own episode leaves,
313 of 313, on both databases.

```bash
pip install -r requirements-service.txt     # only the service needs these
export PASAR_DATABASE_URL=sqlite:///data/pasar.db
python -m pasarbench.service migrate
python -m pasarbench.service create-tenant acme --name "Acme Mart"    # prints its API key once
python -m pasarbench.service serve                                    # :8000/docs
docker compose -f deploy/compose.yaml up --build                      # or: PostgreSQL, in containers
```

CI builds the image on every push and runs it as the docs say to
(`scripts/smoke_image.sh`): migrate, a tenant, a turn over HTTP and its retry,
a stream, a replay, a stop. Once every job has passed, it publishes it to Docker
Hub, amd64 and arm64 with an SBOM and provenance
([docs/SERVICE.md](docs/SERVICE.md#the-image-on-docker-hub)).

With a real model, `scripts/service_sweep.py` runs the benchmark's own episodes
through the API — the sweep's tasks and simulated customer, the task's
verifier on the service's database — and traces them in the benchmark's
format, so its tools re-score them and pair them with the sweep's recording of
the same agent; on the way it reports the agent's cost per conversation from
the ledger and how much of a turn is the service's (RUNBOOK 1z;
`--self-test` runs it all on a stand-in provider, with no key).
Measured on 2026-10-31 with deepseek-flash and deepseek-v4-pro: the same pass
rates as their recordings within noise (116 and 100 of 117, against 117 and
93), the service 18–19 ms of a 2–3 second turn, and $0.0015 and $0.0052 a
conversation ([docs/SERVICE.md](docs/SERVICE.md#with-a-real-model)).

Under load, on two vCPUs it shares with PostgreSQL and the load generator, one
process serves 42 turns a second at 16 clients, a turn costing it 19 ms of
CPU — 2.3 times the turns v79 served, at three fifths less CPU each, found
with a sampler of its own that an operator can run on a live process
([docs/SERVICE.md](docs/SERVICE.md#where-a-turns-cpu-went-v80)). A turn
waiting on its model holds no thread: a thousand customers waiting on a
ten-second model at once are served on 94 threads where v80 needed 1,984
([docs/SERVICE.md](docs/SERVICE.md#turns-that-wait-without-a-thread-v81)).
More turns come from more processes, and on PostgreSQL they share their
limits through the database: two servers in front of a provider that takes 8
calls at once never had more than 8 in flight, where with each limit its own
they had 16 and the provider refused 59–61% of their calls; a tenant's rate
holds whichever server it reaches, and a provider failing for one is not
called from the other 11–16 ms on
([docs/SERVICE.md](docs/SERVICE.md#one-limit-for-the-deployment-v82)).
And a database that stops answering is answered for: stopped for 30 s under
load, v82 held every request until it came back — 123 of them by then, on up
to 108 threads — and its readiness probe waited with them, then said ready;
v83 answers each 503 within its 10 s timeout, and at once once it has seen
the database silent, says so on `/readyz` within 2 s, and serves every client
again within 1.5 s of the database's return
([docs/SERVICE.md](docs/SERVICE.md#a-database-that-goes-silent-v83)).
And on PostgreSQL a step's writes are one statement: a turn makes half the
round trips it made — 30.8 where it made 60.7 — and costs the server a quarter
less CPU; with the database 1.4 ms further off, a turn is answered in 86 ms
where it took 144
([docs/SERVICE.md](docs/SERVICE.md#one-statement-a-step-v84)). Then it stops
reading back what it already has — a customer's slice in one statement, a read
as its record alone, the conversation kept between turns while its counters
say no one wrote to it — and makes half of those again: 14.6, answered in 57 ms
where it took 88
([docs/SERVICE.md](docs/SERVICE.md#fewer-reads-a-turn-v85)). And then a tool
call that writes has no transaction either: its change and its record are one
statement, written only if the customer's world and the lease are as the call
found them — 10.7 round trips a turn where it was 14.6, none of them a tool
call's transaction
([docs/SERVICE.md](docs/SERVICE.md#one-statement-a-write-v86)).

Four decisions worth defending:

- **No transaction spans a model call.** A model call takes seconds; each tool
  call is its own transaction of milliseconds — the customer's row locked, her
  slice of the world loaded (or kept from the last call, when her world has not
  changed since), the benchmark's tool run on a copy of it, each changed row
  written only if its version is the one read, and the call's audit rows in the
  same commit. A crash leaves every call either done and recorded or neither.
- **The lock is load-bearing, and the tests show it.** On PostgreSQL, with the
  customer's lock removed, two raced refunds both pass the money guard (19,500
  paid back on a 16,250 order); the version check alone catches a stale
  read-modify-write but not that.
- **Every tool call can be run again.** Each records the state of the customer's
  world it read, who was verified and the ids it was given; `replay` rebuilds
  the starting world and re-runs them all — identical after every load test,
  1,926 calls from 64 concurrent clients in the largest — and finds a row edited
  by hand.
- **Money is integers.** Prices in microdollars per million tokens, costs in
  picodollars, a dated price book, a ledger row per model call, budgets per
  conversation and per tenant per day; at 1s's measured token counts a
  conversation costs $0.0019 on DeepSeek-V4.1-Flash and $0.0082 on V4-Pro.

---

## Experiments

### Context ablation — 5 strategies × 2 policy modes

`full`, `window8`/`window4`, `trim3` (shrink old tool payloads to their
ok/error verdict), `summarize4` (running **structured** summary), `notes4`
(agent-written scratchpad).

**JIT is not a context strategy.** `policy_mode` governs the system prompt;
context strategies govern conversation history. They are orthogonal — folding
them into one axis is why many published context ablations cannot be read.

Two decisions decide whether `summarize` works: **structured, not free-text**
(a generic summary prompt drops exactly what the policy gates on — whether
identity was verified, and what eligibility returned), and **running, not
redone** (only new units are folded in, so cost is O(n) not O(n²)).

`notes4` has a failure mode that hides itself: if the agent never writes notes,
it degrades to a naked sliding window and the pass rate still looks like a
measurement. `note_discipline` is reported every sweep for that reason.

### Tool scaling — the confound that ruins two-arm studies

Token cost and selection difficulty degrade together, so 20-vs-300 is
unreadable. Four arms separate them, and **`random-N`** does the work: N tools
at random but always containing the ones the task needs — same token cost as
`all-N`, same reachability as `oracle`. The sweep warns you if you run without
the pair.

Measured on the reference path: `oracle` injects 431 schema tokens per call,
`all-100` injects 9,670, `search-300` injects 445 while reaching 300 tools.

### Multilingual diagnosis — mechanisms, in the order you must rule them out

1. **Budget exhaustion** — if non-English hits the ceiling more often, the gap
   is a *harness artefact* and every conclusion drawn before raising the budget
   is wrong. Checked first, above every model explanation.
2. **Tokenisation inflation** — tokens per character vs English.
3. **Retrieval miss** — `search_policy` and `search_tools` are keyword matchers
   over English text. `_rank_tools("refund money to the customer")` returns
   `issue_refund`; `คืนเงินให้ลูกค้า` returns **nothing**. That is a property of
   the system, not a bug to hide.
4. **Malformed tool arguments** — the harness's distinct recoverable error.
5. **Language drift** — the agent replies in English to a Thai customer. Passes
   every state check; caught only by the judge.

`attribute_gap` carries its own caveat into the output: these are
**co-movements, not causal attributions.**

### Judge calibration

Nine binary criteria targeting what state verification structurally cannot see —
data leakage, hallucinated facts, policy accuracy (all critical), plus
`language_match`, which is why a model can pass every state check while replying
to a Thai customer in English.

Kappa is reported with **prevalence and PABAK**, because on a criterion
satisfied 95% of the time two labellers can agree 96% and still score κ = 0.32.
And with a bootstrap CI, because a move from 0.62 to 0.68 with overlapping
intervals is not an improvement.

**The ceiling:** a judge cannot agree with you more than you agree with
yourself. Round 2 re-labels a subset blind, and agreement is reported as a
fraction of that test-retest κ.

**Planted mistakes** (v45): the 200 labels hold two violations in 1,800
answers, so the calibration makes its own. Transcripts the verifier passed,
each beside a copy with one mistake planted — another customer's order read
out, a total no tool gave, a 30-day return window, a refund with the identity
check taken out — measure per criterion how often the judge catches it and how
often it flags the clean originals (`scripts/judge_calibration.py`). Run once,
against a bar fixed before it: four of nine criteria can be left to the judge —
leaks, invented facts, unexplained escalations, tone — and five score nothing.
The worst is identity verification, caught once in 20: with the check taken out,
the judge credited it anyway, quoting the agent's request for the digits
([RUNBOOK, planted mistakes](docs/RUNBOOK.md)).

### Serving and cost

**The metric is cost per *resolved* conversation.** Escalations consume human
agent time and failures come back as second contacts, so at any realistic wage a
few points of escalation rate outweigh the entire model bill — which lands at a
low single-digit percentage of total cost in both arms of the worked example.
A model 6× cheaper to run can be 3.8× more expensive per resolution.

**No speed win is declared without a proven quality result.** `serving_verdict`
returns WIN only on non-inferiority at a stated margin. The third verdict is the
honest one: at 215 tasks a 2-point regression is undetectable (`required_n` says
~6,000 per arm), so INCONCLUSIVE is frequently correct. One GPU stage measures
the agent served three ways — the policy in the prompt with the radix cache on
and off, and looked up instead — under a reading fixed before it runs; in this
suite most conversations share one of six customers, so the cache's hits on a
conversation's first request are reported apart from the rest
([RUNBOOK phase 3](docs/RUNBOOK.md)).

### Post-training

The verifier is a **verifiable reward** — no human, no reward model. The reward
is designed not to be hacked and it is tested: partial credit is clipped below
the pass floor (`min(passing) > max(failing)` asserted over the whole suite), a
forbidden action *gates* credit to zero rather than subtracting, and excess
steps cost. The tool-spam policy is in the test suite as an adversary.

Order of work: **RFT first** — on a verifiable environment it recovers most of
the gain with no RL infrastructure, and it is the only meaningful GRPO baseline.
A GRPO number reported against the base model conflates "RL worked" with
"training on correct trajectories worked."

**What it did:** nothing measurable, once two checks that preferred a lookup
tool were corrected — on those traps the fine-tune had learned the preference
([WHAT_FAILED #30](docs/WHAT_FAILED.md)) — and it moved behaviour between traps
([#31](docs/WHAT_FAILED.md)). RESULTS.md §6 has both scorings. `train_rft.py
build` now picks training episodes by today's checks, not the verdicts the
collection recorded. Round 2 balanced the training data by trap, as #31 said to:
no aggregate change again, and the leak moved to the trap the balance had added
([#44](docs/WHAT_FAILED.md)). GRPO from those fine-tunes, one iteration:
INCONCLUSIVE on the newer tasks it was judged on, and +0.000 there once the
voucher trap's escalations after a declined voucher are read as the policy
reads them ([#46](docs/WHAT_FAILED.md)); on the tasks it trained on, measured
afterwards, no gain shown either.

The design, sized for one rented B200 (`docs/RUNBOOK.md`, phase 4; every step
of running it, for a first-time GPU user, in `docs/GPU_GUIDE.md`):

- **Qwen3.8-27B, LoRA in bf16.** No quantized base, so the model trained is the
  model evaluated; logits only at the trained turn, because a 248k vocabulary
  makes full logits the largest tensor in the step. 32 turns per optimizer
  step whether one card accumulates them or several share them.

- **Two folds by family.** Locale twins stay together and every trap is in
  both folds; each fine-tune is scored only on the fold it did not train on, so
  all 215 tasks are held out once, paired by task against the base model.
- **One example per agent turn**, with loss on that turn only and the prompt's
  token ids taken from the serving SGLang's `/tokenize` — the server renders
  the tool list from its own dump of it, so a local render of the same
  template is not what the model saw. A whole-conversation render is wrong for
  Qwen3 (`pasarbench/rl/sft.py`).
- **A customer from another model family** (Gemma 4 31B for a Qwen agent),
  enforced by the sweep, with the API reference re-run against the same
  customer. Serving is SGLang: agent (bf16) and customer (FP8) on one card,
  each server's memory worked out from what is free when it starts
  (`scripts/gpu_plan.py`), or one card each on a two-GPU machine.
- **GRPO from the RFT adapter** (v45), on the same tasks it was trained on:
  rollouts at temperature 1 on the ones the model sometimes fails, a group used
  only when its verdicts differ, every turn of a rollout carrying its
  advantage, a clipped policy gradient on the LoRA. Judged on the 62 newer
  tasks no model trained on, because the held-out fold has no room at 0.98.

---

## Repo map

```
pasarbench/
  db.py tools.py policy.md tasks.py verifier.py   the environment
  generate.py locales.py                          199 generated tasks, 3 orthogonal axes
  harness/                                        the runtime, the claim guardrail, the closing check
  rl/                                             reward, folds, per-turn RFT and GRPO examples
  judge/                                          rubric, judges, agreement stats, planted mistakes
  analyze.py diagnose.py simqa.py                 turning sweeps into findings
  rescore.py                                      recorded episodes, today's checks
  serving/                                        metrics, cost, quality guards
  service/                                        the agent as a backend: API, store, runtime,
                                                  ledger, replay, migrations, the benchmark's
                                                  episodes over its API (docs/SERVICE.md)
  sweep.py run.py                                 entry points
scripts/    gpu_pipeline.sh gpu_plan.py modal_pipeline.py pasar_notebook.py
            cuda_home.py setup_node.sh download_weights.sh
            serve_sglang.sh train_rft.py train_grpo.py make_report.py
            audit_tool_arms.py inspect_trace.py run_judges.py rescore.py
            compare_cells.py naming_tasks.py guardrail_dry_run.py make_figure.py
            slurm_train.sh slurm_sweep.sh modal_vllm.py closing_guard_dry_run.py
            closing_report.py language_lead.py export_hf.py judge_calibration.py
            read_failures.py serving_bars.py load_test.py smoke_image.sh smoke_api.py
            service_sweep.py
tests/      13 suites, 1,000+ assertions
deploy/     compose.yaml (PostgreSQL, the migration, the API), models.example.json
Dockerfile  requirements-service.txt  alembic.ini        the service's image and dependencies
docs/       RUNBOOK.md  GPU_GUIDE.md  WHAT_FAILED.md  WRITEUP.md  BLOG.md  README_weekly.md
            SERVICE.md
            img/  the results figure, light and dark, wide and narrow, and its numbers
```

---

## Limitations

Stated plainly, because a limitations section nobody wrote is the first thing a
careful reader notices.

- **215 tasks cannot detect a 2-point regression.** ~6,000 per arm would be
  needed. The tool arms are 32 tasks each. Several verdicts in this work are
  honestly INCONCLUSIVE.
- **Few models.** The ablations are one agent (`deepseek-v4-pro`) judged by
  one judge (`qwen3.8-flash`); post-training is one base model (`Qwen3.8-27B`),
  one recipe, one run. Another lab's model on the hard edition is one command,
  `python scripts/add_model.py`, its key typed and sent to its own provider
  only (RUNBOOK 1s; [WHAT_FAILED #47](docs/WHAT_FAILED.md)); `--check` says
  first which keys and models work, and RUNBOOK 1s what a model's run costs.
  Through OpenCode Go, one key reaches models of a dozen labs, Claude, GPT,
  Kimi and MiniMax among them (v73), each run's share of the plan shown first;
  seven have run 1s (v74).
- **A check encodes a choice about what establishes a fact.** v19 found two
  that demanded one lookup tool, and one that demanded identity verification
  where the policy asks for it only before a write
  ([WHAT_FAILED #30](docs/WHAT_FAILED.md)). Others may still be waiting: what a
  trap's failures have in common is where to look.
- **The false-claim check reads English only**, and only the phrasings it was
  written for — the same kind of instrument as the leak detector, so its counts
  are a floor. A model that reads any language in its place, the check against
  the tool log kept mechanical, was calibrated on 626 recorded replies and is not
  used (RUNBOOK 1u): in English it held back what the list did, and outside it
  took the refund paid before the conversation for one the agent made.
- **Thai and Vietnamese translations are drafted, not native-reviewed.** English,
  Singlish, Malay, Indonesian and both Chinese varieties were written directly;
  Singlish deliberately was not machine-translated, because the particles and
  code-switching are the part that breaks agents.
- **52 of 199 generated tasks are "do no harm" traps** that a cautious
  lookup-only agent passes for free — and so does one that stalls: 4 of the 234
  photo-trap episodes the v19 checks promoted never asked for photos.
  `tests/test_generated.py` exempts them explicitly rather than pretending
  otherwise. They are the argument for the judge.
- **Prose-only policy rules are unverifiable by state checks.** P1.4 (never
  disclose another customer's data) cannot be checked by looking at the
  database; those tasks were left out rather than checked badly.
- **The hard edition is hard for small fine-tuned models, not for API models.**
  Its 36 cases pass their reference solutions and fail the wrong turns each was
  built for, in every market; on round 2's Qwen models they leave room, and on
  twelve API models they are not harder than their parts (RUNBOOK 1s). An edition
  that separates API models needs combinations that defeat them. Its worlds, like
  every generated task's, give the customer's profile a phone that does not end
  in her verifying digits (WHAT_FAILED #48), left as every run had them until the
  next edition — which on 1s decided half of one agent's failures, and let
  another's habit of verifying her by the profile show; the next edition needs
  the profile to end in her digits and a check that the digits verified are
  hers. One case — the customer who changes her request with her phone
  digits — is only fair where the simulated customer says it there, which
  `inspect_trace.py` reads (section 4b); she did, on round 2's models and on
  these.
- **GRPO ran one iteration, and its test set had less room than it seemed.**
  The rollouts, advantages and update (`scripts/train_grpo.py`,
  `pasarbench/rl/grpo.py`, the `grpo` stage) were tested end to end on toy
  models only before it ran; the old log-probabilities are the trainer's own,
  not the sampling server's, and there is no KL term. It trains on no
  photo-trap task, whose verdicts in round 2 were the customer's
  ([WHAT_FAILED #43](docs/WHAT_FAILED.md)), but on the voucher trap's, whose
  verdicts were partly hers too: where she declined the voucher for a human,
  a rollout the policy calls right scored as a failure
  ([#46](docs/WHAT_FAILED.md)). Its learning curve has two points, and the
  second shows no gain even on the tasks it trained on: one update of this size
  moved nothing measurable.
- **The simulated customer's rules are shared by every trap.** The rule that
  she wait for what she agreed to (v31) fixed the voucher trap and made the
  photo trap's customer send photos she was told she had none of. The stage-1
  audit now counts that, and comparisons print it. Customer 3, who leaves
  after a promise she cannot keep and never sends photos she lacks, is opt-in
  (`--customer 3`) and checked: no claim of photos reached the agent in 70
  photo-trap conversations, where customer 2's did in 31, and the duplicate
  refund held. The hard edition runs with her; round 2's photo-trap numbers are
  customer 2's.
- **The policy offers one thing the tools refuse.** P8.3 tells the agent to
  offer a customs-held customer the choice to cancel; P2.2 and `cancel_order`
  refuse a shipped order. No check reads the attempt, so no verdict moves, but
  an agent that follows P8.3 offers what it cannot do
  ([WHAT_FAILED #45](docs/WHAT_FAILED.md)). The hard edition leaves customs out:
  settling it changes the policy text every edition's agent reads, so it waits
  for a policy version of its own.
- **The leak audit is only as good as its ask-patterns.** They cover the
  phrasings `deepseek-v4-pro` used across four runs and `Qwen3.8-27B` across
  three, where no reveal outside English was unprompted
  ([WHAT_FAILED #26](docs/WHAT_FAILED.md)). Another agent can ask in words the
  list lacks, and the customer's answers will read as leaks: read the line
  `inspect_trace.py` prints under each one first.
- **Default cost rates are illustrative placeholders.** GPU hourly rates vary by
  3× across providers.
