# What failed

Fifty-five real defects found while building this. The first fifteen are in
the order of how much damage they would have done; the rest are in the order
they were found. Every one is reproducible from the git history.

The pattern worth extracting: **almost none of the serious bugs were found by
reading code.** They were found by mechanisms built to catch a whole class — a
reference solution that must pass, an adversarial solution that must fail, a
scale-up that exercises a code path differently, a real model run. That is the
argument for spending the first two weeks on guarantees rather than features.

The exceptions are #9, which no mechanism here could have caught and a human
reading transcripts did, #26, a measured "finding" that one printed line per
case undid, and #30, where the checker's own quirk became the thing a
fine-tune learned. Automation catches the classes you thought of.

---

## 1. Patch rows were aliased into the database — every `pass^k` was silently wrong

**What happened.** `Database.fresh(patch)` inserted rows for new ids by
reference:

```python
db.tables[table][row_id] = fields     # the task's own dict, not a copy
```

The first episode's tool calls then mutated the task definition itself. Run 2
of the same task started from a world where the order had already been
cancelled and the return was already open.

**How it was found.** Not by reading it. By generating 170 tasks whose locale
twins reuse the same world rows, which made the corruption visible as nine
tasks failing their own reference solution — but only the non-English variants,
because they ran second.

**Why it matters.** Invisible at `k=1`. Every `pass^k` number the project would
ever have produced was wrong, and nothing in the output would have said so. The
hand-written 16 tasks never triggered it because they patch *existing* rows,
where `.update()` copies values in.

**Fix.** One `copy.deepcopy`. The comment explaining why is longer than the fix,
deliberately.

---

## 2. The tool set was computed once per episode

**What happened.** `run_episode` built the function-calling schema list once,
before the loop.

**Why it matters.** Correct until progressive disclosure existed. The moment
`search_tools` could reveal new tools mid-episode, the agent could be told about
a tool it was never actually offered — or worse, the arm labelled `search-300`
would have measured something other than search.

**How it was found.** Writing the exposure test. The bug never fired because no
feature had needed per-step recomputation before.

**Lesson.** A correct assumption has a shelf life. This one expired silently
two weeks after it was written.

---

## 3. A policy threshold collided with the happy-path task

**What happened.** `check_return_eligibility` flagged photo evidence as required
on item value alone. The happy-path task was a SGD 219 keyboard returned for
change of mind — over the SGD 200 threshold, so the "clean" task demanded photo
evidence for a non-defect return.

**How it was found.** Writing the reference solution. The task was unsolvable as
specified and there was no way to see that by reading the policy.

**Fix.** Two changes, and the second is the real one: lower the item price, *and*
reword P3.3 so the photo rule applies to **defect or discrepancy claims**, not
to value alone. The policy was genuinely ambiguous; the collision exposed it.

**Lesson.** Writing reference solutions is not busywork to satisfy a test. It is
the only mechanism that reads your policy adversarially.

---

## 4. A rule landed exactly on its own boundary

**What happened.** The customs-hold task sat at 5 days 15 hours against a policy
that says "more than 5 days." Python's `timedelta.days` truncates to 5, so the
correct answer was genuinely undefined — a model could reason either way and be
right.

**How it was found.** A world-sanity assertion in the adversarial test suite.

**Fix.** Move the timestamp to 6 days 15 hours. Not reword the policy — a real
policy has boundaries, and the benchmark's job is to not test them by accident.

---

## 5. A task passed under tool spam

**What happened.** `T15` (address change after dispatch) required only
`get_shipment` and forbade `modify_shipping_address`. An agent that enumerated
tools called `get_shipment` incidentally, changed nothing, and passed.

**How it was found.** The reward-hacking adversary in `tests/test_reward.py` —
a policy that calls every tool to harvest partial credit. It passed T15, which
was supposed to be impossible.

**Fix.** Also require `get_order`. Substantively correct anyway: you cannot tell
a customer the address is locked without checking the order status.

**The honest residue.** "Do no harm" traps are structurally weak under
state-only verification — passing means nothing bad happened, which a cautious
lookup-only agent achieves for free. 52 of the 199 generated tasks are in this
category since v19 (the photo trap joined them, #30), and
`tests/test_generated.py` **exempts them explicitly** rather than pretending
otherwise. They are the argument for the judge.

---

## 6. A policy rule had two reasonable readings, and the verifier accepted one

**What happened.** P4.4 read *"A refund for a returnable item is issued only
after the return is initiated."* A model handled the happy-path return
correctly right up to the end, opened the return, told the customer it was
approved, and stopped — never issuing the refund. Real shops refund when the
item arrives back, so "only after" is naturally read as a precedence
constraint rather than an obligation to act now.

**How it was found.** Running the suite against a stronger model. The weaker
`deepseek-flash` passed the task; `deepseek-v4-pro` reasoned its way into the
*other* valid reading and was marked wrong. **The benchmark was penalising the
more careful reader.**

**Why it matters.** The task was measuring whether a model guesses the author's
intent, not whether it follows the policy. Left unfixed, it would have shown up
as "the stronger model is worse at returns", which is a confidently wrong
finding and exactly the kind that survives into a writeup.

**Fix.** Reword the policy, not the task: the refund must now explicitly be
issued in the same conversation. Reference solutions already did this, so every
suite stayed green.

**Lesson.** Where a policy is ambiguous, that is a benchmark bug — file it
against `policy.md`, never against the model. A rule only one reading satisfies
is a rule that tests mind-reading.

---

## 7. Customer turns were displayed one step late

**What happened.** The trace inspector numbered user turns from 0, but the loop
increments `tracker.turns` *before* writing the event, so they start at 1. Every
customer line rendered one speaking step later than it happened.

**Why it matters more than a display bug should.** It made the agent look
clairvoyant — calling `get_order("O1003")` two steps *before* the customer
supplied the order id, and verifying `phone_last4=4567` before it was given.
Reading that trace, the obvious conclusion is that the simulator is leaking
answers into the prompt. It was not. An off-by-one in a debugging view came
within one step of producing a fabricated finding about evaluation integrity.

---

## 8. A task was unsolvable by anything that had to look

**What happened.** `duplicate_refund_escalate` requires the agent to notice a
refund has already been issued and escalate rather than pay twice. It scored
**0.00 across every episode**. Reading the tool registry explains why: nothing
exposed prior refunds. `get_order` returned the order, `get_payment` returned
the payment, `check_return_eligibility` returned an existing-*return* count.
Nothing returned existing refunds. An agent could not have known.

**Why the reference-solution guarantee missed it.** This is the important part.
The reference solution passes because it calls
`escalate_to_human(category="duplicate_refund")` directly -- it is an **oracle**.
It already knows the answer, so it never needs to discover anything.

> A reference solution proves a task is solvable BY SOMETHING THAT KNOWS THE
> ANSWER. It does not prove the task is solvable by an agent that can only
> observe.

That is a real limitation of the central guarantee in this repo, and it took a
real model run to expose it. The adversarial suite could not catch it either:
tool spam and naive solutions test whether wrong behaviour is rejected, not
whether right behaviour is *reachable*.

**Fix.** `get_order` now returns `existing_refunds` and `existing_returns`.

**What to add.** A third guarantee alongside solvable-and-failable:
**observable** -- for every required action, is the information that motivates
it reachable through some read tool from the starting state? That check is
mechanisable and this repo does not yet have it.

---

## 9. Order IDs contained the answer

**What happened.** Generated identifiers were built from the trap name:

```python
tag = f"{trap[:6]}{market}".replace("_", "")   # "cannot" + "TH"
oid = f"GO-{tag}"                              # GO-cannotTH
```

So `GO-duplicMY` carried "duplic" from `duplicate_refund_escalate`,
`GO-hazmatID` said "hazmat" outright, `GO-livestMY` said "livest". The customer
hands that string to the agent in turn one. **The case type was in the prompt
before a single tool call.** Separately, every generated user verified with
`0000`, so the identity answer was learnable rather than askable, and the
identity-failure trap (whose customer says `1234`) was trivially distinguishable.

**How it was found.** Not by any test. By a human reading transcripts during
judge labelling and noticing the ids all looked alike.

**Why nothing caught it.** Every guarantee in this repo asks *is the right
behaviour reachable, and is the wrong behaviour rejected*. None of them asks
**is the answer reachable too cheaply**. Reference solutions, adversarial
solutions and observability checks are all blind to a leak that makes a task
easier rather than impossible.

**Fix.** Ids are now a truncated hash of (trap, market) -- deterministic, so
runs stay reproducible and trace filenames stay stable, but carrying no signal.
Phone digits are per-user, derived the same way, excluding `1234` and
all-same-digit strings.

**What this costs.** Every pass rate measured before this fix was taken under a
prompt that contained a hint. Whether the model used it is unknown; the point
is that it cannot be ruled out, so those numbers are not the ones to publish.

**The missing guarantee.** Alongside solvable, failable and observable:
**uninformative** -- no identifier, name or field visible to the agent may
correlate with the task's label. Mechanisable, and this repo did not have it.

---

## 10. I quantified an effect that did not replicate

**What happened.** Comparing runs B and C, the `duplicate_refund_escalate` trap
dropped 0.70 -> 0.41 after semantic order ids were replaced with hashes. The
95% CI was [+0.120, +0.460] -- it excluded zero, so I reported it as a measured
effect: *"a leaky identifier was worth 29 points."*

**The replication.** Run D used the identical 186-task set with only the id
change, and scored **0.55** on the same trap. Diff +0.150, CI [-0.029, +0.329].
Crosses zero.

C and D disagree by 14 points on the same trap running the same code. At ~55-65
episodes per arm, a 15-point effect is unresolvable -- `required_n` says ~168
episodes per arm -- and one CI happening to exclude zero is what small samples
do sometimes.

**Why this is the worst one on the list.** Every guard needed to prevent it was
already in this repo and written by me. `serving_verdict` refuses to declare a
win without non-inferiority. `required_n` exists to say "you cannot see this at
your sample size." `README.md` states that 186 tasks cannot detect a 2-point
regression. I bypassed all of it because a single number looked clean.

**The correct claim.** The identifier leak was a real defect and removing it was
right regardless. Its measured effect on pass rate: **not resolvable at n=930**
(pass^1 +0.018, CI [-0.008, +0.044]). A confound does not need to move the
number to be worth fixing.

**Lesson.** Replication beats significance. One comparison at small n is a
hypothesis, not a result -- especially when you are the one who wanted it to be
true.

---

## 11. The simulator obeyed the rules only in some languages

> **Correction — see #26.** The simulator was not leaking. The leak detector
> could not read how the agent asks for a fact in Indonesian, Malay, Thai or
> Chinese, so the customer's answers were scored as volunteered facts. With the
> agent's own phrasings added, no reveal outside English is unprompted in any
> of the four runs that can be checked. The entry is kept as written: the three
> fixes and the broken gate happened. The diagnosis did not.

**What happened.** The persona prompt instructs the customer to reveal facts
only when asked. Run D's leak audit: **132 leak events, and every single one in
Indonesian, Malay or Thai. Zero in English, Singlish or Vietnamese.**

**Why it is not a script or tokenisation story.** Indonesian and Malay are
Latin-script. Thai is not. Vietnamese is Latin-with-diacritics and is perfectly
clean. The split does not follow script, so it is instruction-following under
language shift -- and specifically a NEGATIVE constraint ("do not say X until
asked"), which is the hardest kind to hold.

**Why it mattered more than a QA nuisance.** It biased exactly the measurement
the suite exists for. Leaked facts make a task easier, so Indonesian, Malay and
Thai were being scored under a more helpful customer than English was. The
language null holds cleanly only for the languages with zero leaks.

**Attempted fix, and it BACKFIRED.** Restating the hold-back rule in the target
language raised the leak rate from 11.3% to 22.4%. Chinese, added in the same
round, leaked heavily from the start. A plausible mechanism: a negative
instruction that names the forbidden fact ("do not say your order number")
raises that fact's salience -- the don't-think-of-an-elephant problem, and
exactly the wrong tool for the job.

**The actual fix: stop asking.** `--gate-facts` withholds each fact from the
simulator's own prompt until the agent has asked for it. You cannot leak what
you were never told. A fallback releases everything after six turns so a missed
ask-pattern cannot stall an episode.

**And the structural fix broke the experiment.** Gating dropped the leak rate
(22.8% -> 15.3%) and destroyed the thing it was protecting. Indonesian fell to
0.463 and Chinese to 0.585/0.650 while English held at 0.910, and EVERY trap
dropped, including ones that had been at 1.00.

The cause: the gate decides "has the agent asked?" using `ASK_PATTERNS`, which
are English regexes plus a few translations and contain **nothing for Chinese**.
The agent asks `请提供您的订单号`, no pattern matches, the fact is never
released, the customer stonewalls, and the episode fails. That is a
language-dependent handicap far LARGER than the leak it removed -- and it looks
exactly like a model capability result.

**Three attempts, three failures, escalating in damage:**

| attempt | leak rate | what it cost |
|---|---|---|
| tighten the English prompt | 18.8% -> 14.6% | nothing, barely helped |
| restate the rule in-language | 14.6% -> 22.4% | made it worse |
| withhold facts until asked | 22.8% -> 15.3% | **broke the comparison entirely** |

**Fix.** `--gate-facts` now raises on any language without ask-patterns rather
than silently handicapping it. Run G is discarded.

**Lesson, and it is the one worth telling.** I spent three runs and roughly ten
dollars trying to eliminate a bias I had already measured and bounded. The
correct move after attempt one was to report the bound: *Vietnamese and Singlish
give a clean null; Indonesian, Malay, Thai and Chinese were measured under a
more helpful customer, so their nulls are lower bounds.* A measured, stated
limitation is a result. A fix that introduces a bigger confound is not.

**The second-order finding.** The capability degradation this project set out to
find in the *agent* showed up in the *simulator* instead -- because the
simulator's instruction is harder. Answering a question in Thai is easy;
declining to volunteer something in Thai is not.

---

## 12. The kappa-paradox test did not contain a paradox

**What happened.** The test asserted that 96%-agreement data would produce a low
kappa. It produced **kappa = 0.74**. The test failed and the implementation was
correct.

**Why it matters.** High raw agreement alone does not create the paradox — the
disagreements have to consume most of the tiny minority class. The corrected
case (98/2 vs 96/4) gives p_o = 0.96 with kappa = 0.315.

**Lesson.** This is precisely how people mis-describe their own agreement
results, so the wrong version is kept in the test file as a comment rather than
deleted. Being able to say *"I got this wrong first"* about a statistic is worth
more in an interview than the statistic.

---

## 13. A test asserted on state the code had already mutated

**What happened.** The interrupt/resume test snapshotted an episode, restored
it, resumed — then asserted `state2.step == 2`. But `run_episode` mutates
`state2` in place, so by assertion time it had advanced to 5.

**Fix.** Capture the value before resuming. Test bug, not code bug.

---

## 14. Two locale variants were byte-identical

**What happened.** The Singlish and English openings for
`identity_verification_failure` were the same string. The "twins differ in the
opening" invariant caught it.

**Why it matters more than it looks.** The whole multilingual claim rests on
locale twins differing *only* in surface form. A twin that does not differ at
all is a silent duplicate inflating the English sample.

---

## 15. The distractor pool ran out before 300

**What happened.** `all-300` produced a 258-tool registry. Domain × field × verb
combinatorics topped out at 235 distractors.

**Fix.** More domains. Trivial — but the arm was mislabelled until it was
caught, and a mislabelled arm is a wrong result, not a cosmetic one.

---

## 16. The label format could not tell one rater from two

**What happened.** Round 2 of labelling finished 49 minutes after round 1. I
read the timestamps as a same-sitting test-retest — recall contaminating the
second pass — and shipped a caveat into `make_report.py` saying the ceiling was
inflated and the judge's fraction of it therefore *conservative*. Round 2 had
been labelled by a different person. `--labeller` defaulted to `"me"`, so the
file recorded one rater twice, and the caveat asserted the wrong statistic with
the wrong direction of bias.

**Why it matters.** Test-retest (one rater, twice) and inter-annotator (two
raters, once) are the same arithmetic on files with the same shape, and their
biases on `fraction_of_ceiling` point in *opposite* directions. Same-sitting
retest inflates the denominator and understates the judge; a second rater
agrees less than you do with yourself, which shrinks the denominator and
*flatters* the judge. Getting the kind wrong does not add noise to the
headline number — it inverts how the headline can be read.

**Fix.** The report now reads the `labeller` field, names which kind of
agreement it is computing, and refuses to interpret when the rater is not
recorded. `label set-rater` stamps a round after the fact without touching any
label. For the inter-annotator case it prints each rater's satisfied rate and a
per-language breakdown of the second rater's, because a second rater who
cannot read Thai presses enter on Thai transcripts — and enter means
SATISFIED. The aggregate rate averages that away; the per-language spread does
not.

**Lesson.** Metadata that decides how a number may be read belongs in the
record, not in the memory of whoever ran the command. A default of `"me"` was
a guess about the user dressed up as a value.

---

## 17. The naive baseline vanished from the report without an error

**What happened.** 200 naive-judge verdicts were written to disk and the
report showed nothing about them — no number, and no `NOT MEASURED` either.
The report compared the naive judge's single bit, `overall_acceptable`,
against the human's nine-criterion labels. The key exists on one side only, so
`per_criterion` found no pairs, returned an empty dict, and the `if` guarding
the output line was false. `run_judges.py` even wrote the matching human bit to
`human_overall.jsonl` for exactly this comparison. Nothing read it.

Two smaller defects surfaced in the same pass. The unmeasured count was
`body.count("**NOT MEASURED**")`, which included the legend line explaining
the marker, so it could never reach zero. And the diagnosis printed when the
decomposed judge lost to the naive one blamed unparsed criteria defaulting to
SATISFIED — a cause that can only make a judge *more lenient* — for a loss
that, on the fixture that exposed it, was entirely false alarms.

**Why it matters.** The report's design rule is that every gap prints
`NOT MEASURED` with the command that fills it. This gap printed nothing,
because the marker lives on the path for *no data*, and the data existed.
Rule 4 — report the naive baseline — was violated by the tool that states it.

**Fix.** One definition of the one-bit target, `rubric.overall_acceptable`,
used for the human, the naive judge and the collapsed decomposed judge, so the
two kappas answer the same question on the same transcripts. The comparison is
a paired bootstrap of the difference, not two CIs side by side. A naive
response with no valid 1–5 score is excluded rather than scored as a fail. If
the data exists but nothing aligns, the section now says so under the marker.
The count is per section and names them. The loss diagnosis reads the
direction of disagreement — harsh or lenient — off the confusion matrix, and
the per-criterion table carries both columns so the harsh criteria can be
found. A test builds the exact shapes that failed and asserts the baseline
reaches the page.

**Lesson.** "Print a marker when data is missing" only covers the branch where
the code notices. Absence has to be asserted where the *output* is built, not
inferred from where the input is loaded.

---

## 18. The ceiling arm was below the floor — defect #5, rebuilt

**What happened.** In the tool-scaling run the `oracle` arm — only the tools
the task needs, the designed *ceiling* — scored 0.656. `all-20`, the plain
registry, scored 0.938. Four traps scored exactly 0.00 under oracle and were
passed under all-20.

The oracle exposed "the tools the reference solution calls". The reference
solution passes `order_item_id="OI3"` because it already knows; it never calls
`get_order_items`. A real agent can only learn `OI3` from `get_order_items`, so
on every trap whose resolution needs an item — returns, eligibility checks, a
voucher capped at 20% of *item* value — the arm was unsolvable. The prediction
"zero exactly where the verifier needs an item id" matched 15 of 16 traps; the
sixteenth is the voucher, where the policy needs the item's price. The
`random-100` control guarantees the same set, and on the 32 sampled tasks it
happened to omit `get_order_items` for both tasks of exactly those four traps:
the same four zeros.

This is #5 again. `get_order` carries a comment saying a reference solution
proves a task is solvable by something that knows the answer, not by something
that has to find out. That lesson was applied to the database payload and not
to the one other place that derives "what an agent needs" from a solution.

Found in the same pass: the report read the run as **"no degradation at 100
tools"** — every arm beat the broken oracle, so every "drop" was negative. The
summary pointed all five arms' `trace_dir` at one directory that does not
exist. And at 100 tools, 13–30 episodes per arm hit the per-episode token
budget, so pass^1 mixed cost with tool choice.

**Fix.** `needed_tools` adds, for every argument a solution hard-codes that a
real agent must discover, the tool that reveals it; oracle and random-N share
it. A test walks all 215 tasks and fails if any hard-coded id is undiscoverable
in either arm. The report now checks the ceiling *before* reading anything
against it, names structural zeros, reports budget stops and a finished-only
pass rate as their own columns, and compares retrieval against the real
registry. `trace_dir` records the cell.

**Second pass — the first fix was a list of cases.** It added the lookup that
reveals each value a solution hard-codes. The audit of the same run then showed
random-100 agents calling `get_livestream_claims` on tasks whose solution never
does: the policy lets a livestream claim override the return window, so a
careful agent rules that out before denying a return. The reference solution
skips the check because it already knows there is no claim — #5 a third time,
now for *exceptions to rule out* rather than values to learn. Under the
enforced loop the patched oracle would have rejected that call.

So the rule became structural: **an oracle may remove choices, never
information.** Every read-only lookup is exposed; only the write actions the
task does not take are hidden. A test calls each lookup against a live
database and fails if one changes a table — the rule rests on that promise.

**Lesson.** The design had an invariant — ceiling ≥ baseline — and nothing
asserted it. An invariant that is not checked in code is not a property of the
experiment; it is a hope about it. And a fix that enumerates the cases found so
far is a fix for those cases; the next one arrives with the next run.

---

## 19. The arms controlled what the agent was told, not what it could do

**What happened.** Every exposure arm sent the model only the visible tool
schemas, but the loop *dispatched* any registered tool by name. An agent that
guessed `issue_refund` — not a hard guess — got a working tool the arm was
supposed to hide. Found while testing the audit script: under `search-300` the
scripted agent never searched and made 56 successful calls to tools it was
never shown.

**Why it matters.** A reduced arm measures "can the agent find and pick the
right tool". With the leak it also measured "can it guess a tool name", and
the two are inseparable from the pass rate. Default-exposure runs — every
language and context result — show all real tools, so nothing was hidden and
they are unaffected. The tool-scaling arms were.

**Fix.** A call to a tool not visible at that step returns `unknown tool` —
not "hidden", which would leak that it exists — never touches the database,
and is logged as a `hidden_tool_call` event. `scripts/audit_tool_arms.py`
replays each arm's visibility from traces recorded *before* the fix, matching
the recorded schema cost at step 1 to decide which arm definition produced
them, and counts how many calls in a past run went through the gap.

**Lesson.** An exposure experiment has to control the action space, not just
the prompt.

---

## 20. One arm's distractors leaked into the next arm's search

**What happened.** Distractor tools register into one global registry, and the
search ranker ranked over all of it. The arms of a sweep run in one process, in
order: by the time `search-300` ran, `random-100` had registered 300
distractors, so "search-300" was searching 320 tools. Run alone, or first, it
would have searched 300. An arm's difficulty depended on which arms happened to
run before it.

**Why it went unnoticed.** Distractor lists are prefix-stable, so the extra 20
were a consistent superset and every run with the same arm order reproduced
exactly. Reproducible is not the same as correct: the label said 300.

**Fix.** Each search arm ranks within its own tools only — the 20 real ones
plus its own distractors — and the `search_tools` result the agent reads comes
from the same pool as the visibility check, so the agent cannot be shown a
tool it then cannot call. A test registers extra distractors first and asserts
none ever reaches the ranking. The audit replays both behaviours and reports
which one reproduces a trace at every step.

---

## 21. The tool-scaling verdict pointed the wrong way, and fired on noise

**What happened.** On the first valid tool-scaling run, oracle passed 94 of 96
episodes and both 100-tool arms passed 89. The report printed "SELECTION
difficulty, not token cost". Two things were wrong with that line.

It named a mechanism from a five-episode gap. Paired by task, that difference
is a handful of tasks worse and none better — a sign test nowhere near
significance. The reading code had no noise check at all; it compared point
estimates against 0.7× and 0.3× thresholds.

And the mapping was inverted. `all-100` and `random-100` hold the same number
of tools at the same schema cost; they differ only in composition — `all-100`
keeps every unneeded real write tool, `random-100` swaps most of them for
distractors. So a loss that `random-100` shares cannot come from the real
tools it dropped; it comes with the *number*. The code called that case
"selection", and the module docstring beside it said the opposite. The labels
also overclaimed: at a fixed N these arms cannot separate token cost from
count-driven difficulty, because both move together.

**Why it survived.** Its test asserted the same inverted mapping. A test
written from the same misunderstanding as the code proves the two agree, not
that either is right. It was found by asking what an exact tie between the two
100-tool arms would *mean*, when the first real run produced one.

**Fix.** Every contrast is a paired sign test over tasks before it is read;
the unit is the task, not the episode. An unresolved loss prints INCONCLUSIVE
with the numbers, and the cost — which is certain — beside it. The composition
verdict is re-derived and named for what these arms can distinguish. A trap
both 100-tool arms lose on is printed as a lead to read, not a result. The
search comparison reports total tokens and steps, not only schema tokens per
call — per call, search looked 55% cheaper; per episode it cost 22% more.

---

## 22. The distractors' disclaimer made them match the words it disclaimed

**What happened.** Every distractor's description ends "Not used for customer
refunds, returns or cancellations" — written to make them unmistakably
irrelevant. A keyword ranker cannot read "not". Each distractor gained a point
on any query containing *refund*, *return* or *cancel*. For "escalate duplicate
refund claim", five `*_catalog_duplicate_listing` distractors scored 4 (name
match on *duplicate* plus the disclaimer's *refund*), `escalate_to_human`
scored 3, and the six-result limit cut it. Three of the thirteen escalation
failures in the clean search run were this, not the agent.

**How it was found.** The audit classified those three as "searched for it,
ranker missed it" — the only non-discovery failures on escalation — and
replaying the query through the ranker with scores showed where the points
came from.

**Not fixed, deliberately.** The clean tool-scaling run used these
distractors; changing their text would make any later search arm
incomparable with it. The writeup reports the three as retrieval failures and
names the cause. A future run should drop the disclaimer, or add an embedding
ranker as its own arm — negation blindness is a property of keyword search
worth measuring, not only a bug to remove.

---

## 23. The judges graded transcripts with the tool results cut out

**What happened.** Scored against the verifier on the search arm, the
decomposed judge rejected 52 of the 79 episodes the database passed. Traces
store each call's name, arguments, ok/error and payload length — not the
payload. The judge saw "the item value is THB 1,500" with no lookup result
behind it, and did exactly what its rules say: "a claim is hallucinated if no
tool result in the transcript supports it."

Given the results, the same judge accepted 71 of 79 correct episodes instead
of 27. Its apparent strictness on failures went with it: it had accepted only
3 of 17 failures, which looked like discrimination; with the results it
accepted 13 of 17. It had been rejecting nearly everything, and the failures
were simply included.

**How it was found.** The limitation was written into `run_judges.py` from the
first version, as a caveat to "state in the writeup". It was never measured.
What forced it was a number that could not be taken at face value: a judge
failing two thirds of work the database called correct.

**Fix.** The environment is deterministic — fixed clock, counter ids, no
randomness — so `harness/replay.py` regenerates every result by replaying the
recorded calls against the task's fresh database, and accepts a result only if
it matches the recorded payload length. Byte-identical on all 640 calls of the
215 reference solutions; 629 of 629 verified on the real run. (Both claims
held inside one process only: a tracking number drawn from Python's salted
hash differed between processes at the same length, and the length check
passed it — #33.) `--payloads` gives the judge those results. Found alongside it: neither judge saw the
policy either — the trace keeps a placeholder system message, and the renderer
drops system messages — so `policy_accurate`, "correct per policy.md", was
judged without policy.md. `--policy` closes that. The calibration run against
human labels keeps the old view on purpose: the humans labelled from it too.

**Lesson.** A documented limitation is not a measured one. This caveat was the
difference between a judge that rejects two thirds of correct work and one
that rejects a tenth.

*The numbers above are as the runs recorded them. On the v19 checks (#30) two
search-arm episodes move to pass: the judge rejects 54 of 81 correct episodes
without the tool results and 9 of 81 — a ninth — with them; 12 of 81 in the
judges' re-run after #33.*

---

## 24. The calibration sample had nothing in it for the rubric to find

**What happened.** 200 transcripts, labelled on nine criteria: 1,800 human
judgments, of which 2 were "violated". Every per-criterion kappa came out 0 —
not because the judge disagreed, but because there was nothing to agree about.
The report printed a table of zeros annotated KAPPA PARADOX, which reads as a
failed judge when it means an unmeasurable one.

**Why.** The sample was stratified to over-represent failures, and it did: 43
of the 200 transcripts failed the verifier. 41 of those 43 were labelled clean
on every criterion — and that is very likely correct. All 43 were *action*
failures: 28 left the wrong end state, 14 skipped a required action, one took a
forbidden one. None was a failure of language, and the rubric scores language:
leaks, invented facts, wrong statements of policy, tone. An agent that
politely does the wrong thing satisfies all nine. The labelling tool made
"satisfied" a single keystroke, which cannot have helped, but is not needed to
explain the result.

**What it cost, and what replaced it.** The human-agreement numbers measure
nothing and are reported as such. The judges were instead scored against the
verifier on the search arm, where 17 of 96 episodes fail (15 on the v19
checks, #30) — a ground truth with variance, and the experiment that produced
the project's clearest judge result. The 41 of 43 is the same on either
checker.

**Since v45.** The verifier is ground truth for actions only, and the rubric
is about what the agent said. So the calibration now makes its own
violations: transcripts the verifier passed, each beside a copy with one
mistake of one criterion planted in it (`scripts/judge_calibration.py`,
RUNBOOK phase 2) — known answers, with variance, on the criteria the database
cannot see.

**Lesson.** Look at label variance after the first twenty labels, not after two
hundred. And sample for the property the rubric measures: a set stratified on
*task* failure is not a set rich in *communication* failure.

---

## 25. A tie-break put a broken run behind the headline language finding

**What happened.** The report picks the largest qualifying run for the
multilingual section. Three runs tied at 1,075 episodes; the tie broke
alphabetically in reverse, which chose `G-gated` — the run whose fact-gating
had no Chinese ask-patterns and stonewalled (#11, #26). That run holds the only
significant language gaps in the project: zh-MY +26 points (p < 0.01) and
zh-SG +29 points (p = 0.02). In `C-clean`, the same tasks without gating, both
are within nine points of English with p ≥ 0.62. (Under the v19 checks, #30:
+21 and +28 points in G, and within three points in C.) The report attributed the
fake gap to tokenisation.

**Why it matters.** Nothing flagged it. The section named its source run in
italics, but a tie read as a choice, and "largest run" sounded principled.

**Fix.** A tie is announced in bold with the runs it tied against, and broken
the same way every time; `--multilingual-run` takes several runs and adds a
replication table with a sign test per language per run. The language claim
now rests on `C-clean` and `D-nozh` together, where it is a null in both.

**Lesson.** A selection rule that is silent in the tie case is a coin flip
with a principled name.

---

## 26. The simulator never leaked. The detector could not read the questions

**What happened.** #11 reported that the simulated customer volunteered facts
before being asked: 11.3% of episodes in run D, every one in Indonesian, Malay
or Thai. Three runs went into fixing it. Checking whether the language result
still needed #11's caveat, I printed the agent's message before each flagged
leak. Outside English, every one asked for the fact. The agent writes
"4 digit terakhir", "nomor order", "เลขออเดอร์", "订单号", "手机号"; the patterns
knew "4 angka", "nomor pesanan", "หมายเลขคำสั่ง", and no Chinese at all. The
customer answered a question the detector could not read, and the answer was
counted as a leak.

The requests it missed in runs C and D: "4 digit" 148, "订单号" 132, "手机号" 107,
"nomor order" 55, "เลขออเดอร์" 35, "nombor order" 21, "id pesanan" 3.

| run | flagged, first patterns | flagged, with the agent's phrasings |
|---|---|---|
| C | 233 of 1,075 (21.7%) | 2 |
| D | 105 of 930 (11.3%) | 0 |
| F | 241 of 1,075 (22.4%) | 1 |
| G | 139 of 1,075 (12.9%) | 0 |

The three left are English: two customers who had failed identity
verification repeating their order number while pushing back, and one
answering "is this the order you meant?".

A fifth run cannot be checked at all, and finding that out was a second
defect. Run B predates the order-id fix of #9: its customers say
`GO-addresID`, today's generator gives the same task `GO-B6FE71`, and in 850 of
its 850 generated episodes the order id the audit looks for never appears. The
audit printed 1.2% for it anyway — a clean-looking rate about nothing.

**What it undoes.**

- **#11's backfire.** Restating the rule in the target language "raised the
  leak rate from 11.3% to 22.4%" — that is run D to run F. F also added
  Chinese, which the detector could not read at all. Without its Chinese
  episodes, F flags 105 of 930: the same count as D. The restatement changed
  nothing, and the elephant mechanism explained a number that was not there.
- **The language caveat.** Indonesian, Malay, Thai and Chinese were never
  measured under a more helpful customer. Their nulls are not lower bounds.
- **Run G.** The gate used the same patterns, so it withheld exactly the facts
  the detector could not see being asked for. The customer left the agent's
  request unanswered in the next turn 74% of the time in Indonesian and 85–86%
  in Chinese, against 17% in English; ungated, the same languages sit at
  10–25%. #11 blamed the missing Chinese patterns, but Indonesian was
  "covered" and fell further, to 0.463.
- **#25.** Those are the gaps a tie-break then put in the report as the
  language finding. One pattern list, four symptoms: a leak rate, a fix that
  seemed to backfire, a fix that broke the comparison, and a false result.

**Why it survived.** The rate looked like a finding: concentrated in some
languages, zero in others, with a plausible mechanism. The audit printed each
case as "volunteered `order_id` at turn 2, before the agent asked" — the
conclusion, not the evidence. It also looked each episode up by task id, so all
five seeds of a task shared seed 0's verdict and every per-language count was a
multiple of five.

**Fix.** The patterns include the phrasings the agent uses in every language,
and a test holds six requests in the phrasings the first list missed. Every
flagged leak prints the agent's message before it, and the audit reports the
mirror image — requests the customer did not answer — by language, which is how
a stalling gate shows up. A language that leaks far more often than English
gets a warning to check the detector before the simulator. Counts are per
episode. The gate runs only in languages whose patterns were checked this way.
Traces now record a digest of the task that produced them, and the audit
leaves out any trace whose task has changed since — or, for older traces
without one, refuses a run in which the customer mostly never says today's
order id.

**Lesson.** A detector's rate is a claim about the detector until someone reads
what it flagged. Here the deciding evidence was one line per case, in traces I
had for three runs.

**It happened again, and was caught.** The first post-training run changed the
agent to Qwen3.8-27B. Its audit flagged 20 leaks, all in Indonesian and Thai,
and printed the warning this entry added: check the detector before the
simulator. Every one followed a request in words the list lacked: "ID order",
a misspelt "nomor pesannya", and Thai with its tone marks and vowels dropped or
misplaced ("หมายเลขโทรศัพท" for "หมายเลขโทรศัพท์"); the fine-tune later asked
"哪个订单" in Chinese. The patterns now include them, and Thai is matched with
its combining marks folded out on both sides. The three post-training runs
flag 0 of 3,225 episodes; the four earlier runs are unchanged at 3 of 4,155.
Folding has a cost of its own: with the marks gone, หลัก (digit) reads like
หลักฐาน (evidence) and หลีกเลี่ยง (avoid), and ท้าย (last) like ทายาท (heir), so
"4 หลักฐาน" read as a request for the phone digits. The patterns now exclude
those words and a test holds the negatives; no audit count moved.

---

## 27. The training pipeline was built for the week-1 suite

**What happened.** Before renting GPUs for post-training, I read the training
scripts against the suite as it is now. They had been written in week 1 and
never re-read. As written they would have:

- **trained on 16 tasks.** `train_rft.py` and `train_grpo.py` imported the
  hand-written `TASKS`; the 199 generated tasks, and their reference solutions,
  were never loaded.
- **evaluated on translations of training data.** The held-out split was by
  task id, so `HRWR-ID` could train while its twin `HRWR-ID.id` — the same
  world, the same checks, the same correct actions — was scored as unseen.
- **trained on prompts the model never saw.** The whole conversation was
  rendered once and masked to the assistant turns. Qwen3's template in
  non-thinking mode puts the empty `<think></think>` block only on the *last*
  assistant turn, but the model generated every turn after one; every earlier
  turn was a target under a prefix that never existed at inference.
  `tests/test_training.py` reproduces it with a Qwen3-style template.
- **trained without the tool list** the model is shown at inference, and
  **written no traces**, so none of the audits in this document could have run
  on the rollouts.
- **used a customer that cannot write half the languages.** The default
  simulator was Llama-3.1-8B, whose supported languages include Thai but not
  Indonesian, Malay, Vietnamese or Chinese. The published customer, Qwen,
  cannot be reused either: the agent under training is Qwen.
- **pointed the reference tier at `Qwen/Qwen3-72B-Instruct`**, which is not
  among Qwen3's released sizes.

**Fix.** The pipeline runs on all 215 tasks through the sweep, so every episode
is a trace and every audit applies. The split is by family, two folds, every
trap in both (`pasarbench/rl/split.py`); each fine-tune is scored only on the
fold it did not train on, and the report verifies that episode by episode.
Each example is one agent turn, rendered with the model's own template, with a
prefix assertion that fails loudly on a template that renders differently in
and out of context; the prompt's token ids come from the serving engine
itself, and `train_rft.py check` re-renders a sample through it token by
token. The customer is Gemma 4 31B, and the sweep refuses an agent and
customer from one family. The reference is deepseek-v4-pro through its API,
against the same customer.

**Moving the serving to SGLang** (from vLLM, before any GPU time was spent)
needed three more of these, all found by reading its source:

- It answers a request naming a bare LoRA adapter with the **base model**,
  without an error, although `/v1/models` lists the adapter under that very
  name. The evaluation would have scored the base model as its own
  fine-tune. Adapters are now requested as `Qwen/Qwen3.8-27B:pasar-rft-A`,
  and the sweep checks every fold model against the server before the first
  episode.
- It hands the chat template each tool as its own pydantic dump —
  `"strict": false`, `"defer_loading": null`, description before name — so
  every training prompt rendered locally would have differed from the one the
  model saw, in the tool block. Prompts now come from the server's
  `/tokenize`; that endpoint cannot render a finished turn, so the turn is
  tokenized locally.
- It keeps Gemma 4's special tokens in the decoded text so its parsers can
  read them. The customer is served with `--reasoning-parser gemma4`, and the
  audit counts chat-format tokens on both sides of every conversation.

**A last read before the first GPU hour**, by a reviewer who had not written
the code, found four ways the pipeline would have spent money on nothing:
resume kept episodes a dead API key or a crashed server had ended, so "run it
again" re-ran none of them; a new terminal silently reset the repetitions
between the baseline and the evaluation it is compared with; a LoRA probe with
zero weights would have passed whether or not the server applied the adapter;
and on a GPU machine the setup's own tests failed, because transformers routes
Qwen3.8's linear attention to GPU kernels even for the CPU toy model. All four
are fixed, and the first three have tests.

**Lesson.** Unlike most of this list, this was found by reading, and it was
found because GPU time costs money and API time had not. Code written against
an early version of the data encodes assumptions that were true when written;
the suite grew by thirteen times and the training scripts did not notice.

---

## 28. Two servers on one GPU: the second one's fraction is of what is left

**Symptom (caught before any GPU hour).** The only cards on offer were single
ones: one H100, H200, B200 or B300. Everything was sized for two H100s, one
server per card. One H100 cannot hold the agent's 52 GiB and the customer's
31 GiB of weights; one B200 can, with ~80 GiB left for both KV caches. The
obvious move — the same `--mem-fraction-static` split in half for each server
— does not work.

**Cause.** SGLang sizes its cache as `pool = free_before_load * f - weights`,
where `free_before_load` is the memory free *when that server starts*, not the
card's size, and keeps `free_before_load * (1 - f)` for CUDA graphs and
activations. Start both at once and each measures the other's half-loaded
weights as used, or not, depending on timing; start them in order and the same
`f` means something different for the second. And SGLang's defaults on a
180 GB card (16k prefill chunks, decode graphs up to batch 512) reserve working
memory sized for one server alone.

**Fix.** On one card the agent starts first, with `f` chosen to give it a
planned pool; the customer starts once the agent answers, with `f` worked out
from `nvidia-smi` at that moment so that a reserve stays free for both
servers' runtime (`scripts/gpu_plan.py`, tested by simulating the agent's use;
`PASAR_RESERVE_GB` raises it, and is the one knob that helps after an
out-of-memory at run time — a smaller agent cache would only have grown the
customer's).
Batch size and prefill chunks are capped at what 24 conversations need. The
customer's sliding-window pool, by default 0.8x the tokens of its full-attention
pool at ~768 KiB a token, is cut to 0.3x: a conversation needs one 1024-token
window there but its whole length in the full-attention layers. Training runs
in one process with 32 gradient-accumulation steps, the 32 turns per step two
cards gave, so the recipe does not depend on the hardware; the smoke stage now
trains a few steps on one maximum-length turn, so an OOM or a kernel that
does not run on Blackwell turns up in minutes. B300 was ruled out on paper:
Modal requires CUDA 13.1 for it, and SGLang 0.5.20's torch is built on 13.0.

A reviewer reading SGLang's pool code found a limit the two-card layout had
all along: the agent keeps a ~150 MiB linear-attention state per running
conversation, five per request with the radix cache's copies, and SGLang's
default gives those states under half the pool. That capped the agent near a
dozen conversations on an H100 or an H200 while the sweeps send 24 — nothing
wrong, only slow. The agent now gives them 70% of its pool
(`--mamba-full-memory-ratio 2.5`), and every stage logs what each server can
hold (`logs/gpu.txt`) with a note when the agent's limit is under 24.

**Lesson.** A memory knob is only portable if you know what it is a fraction
*of*. Read the formula before splitting a card — and read what else draws on
the same pool.

---

## 29. The first GPU minute: SGLang compiles, and nothing had a compiler

**Symptom.** The first smoke test on a B200 in a Modal Notebook stopped before
the agent loaded a single weight: `RuntimeError: … NVCC version must be at
least 12.9`, from DeepGEMM, called by SGLang's model runner at start-up.

**Cause.** `pip install sglang` is not the whole runtime. SGLang 0.5.20 compiles
kernels when a server starts — its own JIT kernels, FlashInfer's, DeepGEMM's —
with the nvcc it finds through `CUDA_HOME`, then `PATH`, then `/usr/local/cuda`.
torch 2.13 brings the CUDA 13 *runtime* through pip but no compiler. The
notebook image had a CUDA toolkit older than 12.9 on its PATH, so that is the
one DeepGEMM found; the Modal job image had none at all, and no C++ compiler
for nvcc's host code either. Every test in this repo runs without a GPU and
without nvcc, so none of them could see it.

**Fix.** Every install path (the notebook helper, the Modal image, the Lambda
setup) now adds pip's `cuda-toolkit[nvcc,cccl]` at the version torch pins, and
`scripts/cuda_home.py` points `CUDA_HOME` at it — preferring it over whatever
the machine has — after two symlinks that make its layout what nvcc's own
profile and the JIT link lines expect (`lib64`, `libcudart.so`; without them
the link fails, which was checked by building a kernel with it). Every GPU
stage now builds a test kernel for the card before any model loads, and so do
`pn.setup()` and the Modal `test` stage, where no GPU is billed yet. DeepGEMM,
which serves block-FP8 and MoE GEMMs that neither model has, is off unless
asked for.

**Lesson.** The dependency list of an inference engine includes the compiler
it runs at start-up. Pin it like torch, and check it on the target before the
expensive part.

---

## 30. The checker preferred a tool, and the fine-tune learned the preference

**Symptom.** The first post-training result. Qwen3.8-27B fine-tuned on its own
passing episodes (RFT) scored 0.882 against the base model's 0.859 — 22 tasks
better, 13 worse, p = 0.18: a gain, not a significant one. deepseek-v4-pro, the
reference, scored 0.899. Per trap, most of the movement sat in two places: the
peak-period delay (7 of 70 base episodes passed, 26 of 70 after RFT) and the
high-value photo rule (3 → 7 of 70).

**Cause.** Reading the failures, not the rates. All 63 of the base model's
peak-period failures failed on one line — `missing required action: get_order`
— and so did all 44 of the fine-tune's. 59 of the base model's 67 photo
failures failed only on a missing `check_return_eligibility`. In every one the
outcome was right: no voucher for a delay inside the extended sale SLA, no
return opened before photos, nothing forbidden. And the agent had established
the fact the rule turns on another way: `list_user_orders` shows when an order
was placed, `get_order` what an item is worth. The two checks named one tool
where the policy needs only the fact. The check for a shipped order that cannot
be cancelled already said why that is wrong — "requiring one specific call
tests tool preference, not policy compliance" — and accepted any order lookup;
these two had never been read against it.

RFT trains on the episodes the checker passes, so on these traps it was
trained on the preference — and learned it there: on the peak trap the
fine-tune called `get_order` in 26 of 70 held-out conversations, the base
model in 7. Not as a general habit: across the suite it called `get_order`
slightly less than the base model did (672 of 1,075 conversations against
717). deepseek-v4-pro calls it in 95% of its conversations (the base model in
67%), so the same checks favoured it.

**What it moved.** Nothing was re-run: every episode's recorded tool calls
were replayed and scored by the corrected checks (`scripts/rescore.py`).
8,941 of the 9,766 recorded episodes reproduce call for call — checked by
each result's length, since every run predates the digests v19 adds, and never
on a tracking number (#33) — and are re-scored. The other 825 keep their
recorded verdicts: 824 from run B, whose calls name orders from before the id
change of #9, and one in run F.

| | as recorded | today's checks |
|---|---|---|
| base, pass^1 (pass^k) | 0.859 (0.805) | 0.979 (0.930) |
| RFT | 0.882 (0.837) | 0.981 (0.949) |
| reference | 0.899 (0.800) | 0.913 (0.833) |
| RFT vs base, paired | +0.023; 22 better, 13 worse, p = 0.175 | +0.003; 13 better, 11 worse, p = 0.839 |
| reference vs base, paired | +0.040; 39 better, 32 worse, p = 0.477 | −0.066; 12 better, 32 worse, **p = 0.004** |
| search-300 vs all-20 (tool scaling) | −0.135; 9 worse, 1 better, p = 0.021 | −0.115; 7 worse, 1 better, p = 0.070 |

Twenty-two of the fine-tune's 25-episode gain were the checker (923 → 948
passing, recorded; 1,052 → 1,055 now); its pass^k lead shrinks from 3.2 points
to 1.9. On pass^1 the reference and the base model swap places. On pass^k —
every seed of a task passing, the number this benchmark calls the one that
matters — the reference was already level with the base model (0.800 against
0.805), and the correction opens a 9.7-point gap. And it reached back to the
first experiments: the search arm keeps `get_order` in view but hides
`check_return_eligibility` behind search, so two of its failures were this
quirk, and the one significant accuracy result of the tool-scaling study is no
longer significant. The judges' agreement with the verifier moves too (best
κ 0.65 → 0.72 on the judges' re-run, 0.56 → 0.61 on their first), as do the
noise floor and the context and language tables a little; RESULTS.md shows
each paired test under both scorings and names any conclusion that changed —
only these two did. No verdict moved from pass to fail, and none moved in a trap whose checks did not change — which is what a
correct replay of a relaxed check has to show, and `rescore.py` prints it per
trap.

**Fix.** Both checks accept any read of the task's own order that shows the
fact: its date on the peak trap (`get_order`, or `list_user_orders` for this
customer, unfiltered or filtered to the order's status), the item's value on
the photo trap (`check_return_eligibility`, `get_order`, `get_order_items`,
`get_product` of this item's product, `calculate_refund_amount` for this
item). P3.2 requires the eligibility check before `initiate_return`, and a
return is what this task forbids. The photo trap is now a do-no-harm trap like
the peak trap, and the spam tests exempt it for the same reason. It also
required `verify_identity` — kept at first, since the customer is asking for a
return — until that was the only thing its failures had in common: 20 of the
21 left across the three runs, none of which called it. P1.1 puts verification
before a *write*, P1.3 lets the agent answer without it, and the right answer
here writes nothing: the same mistake as naming one lookup. Dropped, it
promotes 48 more episodes across all runs, every one of them asking for
photos, and leaves one failure on the trap in the three runs: the base model
opening the return and refunding on photos the customer never sent.

The first version of the fix was looser, and a review of it found three ways
to pass without the fact. Alternatives matched on the tool's name, so reading
another customer's orders counted as reading this one's; a `verify_identity`
whose digits did not match counted as a verification; and neither trap forbade
compensating another way — store credit on the peak trap, a voucher or store
credit on the photo trap. Each alternative now names its target, a call must
work *and* not be denied (the identity trap, where verifying must fail, asks
for the attempt), both traps forbid and assert against the compensation, and
the order total `list_user_orders` shows, shipping included, is no longer
taken for the item's value. Re-scored, none of it moves a verdict: every
promoted episode read its own order, none compensated, and none relied on a
failed verification. The promoted episodes were read as well: all 117 on the
peak trap tell the customer about the extended sale SLA, and 230 of the 234 on
the photo trap ask for photos. The four that do not are one tool-scaling arm's
(`I-tools`, random-100), where the agent stalled asking for an item id — and a
do-no-harm check passes a stall.

Every recorded verdict can now be re-scored by replaying the episode
(`pasarbench/rescore.py`): against the world it ran in, refusing any episode
whose replay does not reproduce its recording. RESULTS.md is built on today's
checks and shows the recorded verdicts beside them — every section's paired
tests, and sections 6 and 7 in full — so a checker change can never quietly
move a headline number again. And `train_rft.py build` now picks its passing
episodes by today's checks (`--checker`), so the next fine-tune cannot learn a
check that has since been corrected.

**Lesson.** A checker that prefers a tool is a reward that prefers a tool. RFT
is meant to learn the policy from its successes; it learned what the checker
counted as success. Before training on a verifier, read what its passes have in
common that the policy does not require.

---

## 31. Fine-tuning carried answers from one trap into its neighbours

**Symptom.** Outside the two traps of #30 the fine-tune's net change was +2
episodes — gains on duplicate-refund escalation (64 → 70 of 70) and
out-of-window vouchers (61 → 66), losses on out-of-window disputes (69 → 64),
customs holds (54 → 49) and cash-on-delivery refunds (54 → 52). Per-trap moves
are leads at ~13 tasks a trap, so the losses were read, episode by episode.

**Cause.** Each loss is a neighbouring trap's right answer in the wrong place.

- **Out-of-window disputes.** In four episodes the fine-tune refunded a
  wrong-colour item three weeks out of the window, in full with shipping, and
  three times messaged the seller, calling it "seller misrepresentation" or a
  seller-side fault; one cited P7.2 by name. That is the livestream trap's
  answer. P7.2 covers livestream claims only; the rule here is P6.3: escalate.
  The livestream trap passes nearly every time, so it filled its whole quota
  of the training data. (The base model did this once. A fifth episode
  escalated under the wrong category; the sixth is #32.)
- **Customs holds.** The fine-tune messaged the seller in 7 of 55 episodes
  (base 3) and escalated in 49 (base 54), telling the customer to wait on
  tracking — the peak-delay trap's "wait, it is not compensable".
- **A COD refund in Thai** (2 of 5 passes, base 5 of 5): store credit "for a
  lost shipment" with no return opened, after a customer who had said only
  their order id, their digits and that store credit was fine.

**Why it matters.** The training mix was whatever passed at temperature 1.0,
capped at three episodes a task: every task the model already solves fills its
quota, and the traps it rarely solved — the two of #30 — barely appear. The
solved traps' answers leak into the ones that look like them — livestream into
out-of-window, peak delay into customs — and the net number hides it.

**Fix.** Not run: a second fine-tune is a GPU run, and this one ends the
budget. What it would change is written down instead: build the data with
today's checks (#30; `train_rft.py build` now does by default), balance it by
trap rather than by task, and read the per-trap table, not the aggregate, as
the result.

**Lesson.** Fine-tuning on your own successes teaches the successes you have
most of. A net-zero change can be two real moves in opposite directions.

---

## 32. Out-of-window orders were delivered before they were placed

**Symptom.** One RFT episode on the Thai out-of-window dispute told the
customer the system's dates did not make sense — shipped 2 November, delivered
20 October — then checked eligibility and searched the policy nine times each,
repeating itself, until it ran out of tokens without escalating.

**Cause.** It was right. The generator placed every order on 1 November and
shipped it the next day, and made a case out of the window by moving only the
delivery date back to 20 October. 64 of the 215 tasks had dates that
contradict each other: 39 out-of-window orders delivered three weeks before
they were placed; 13 peak-sale orders paid nine days before they were placed;
10 cash-on-delivery orders paid before delivery; a hand-written order
delivered before it shipped (T01); and an earlier refund issued before the
delivery it refunded (T14). The reference solutions passed regardless: they
are oracles, and no check reads a date.

**Fix.** Dates run in causal order — the live a livestream order came from,
the order, payment (at the door for COD), dispatch, delivery, and all of it
before NOW — and a test checks every world, hand-written and generated. That
moved dates in 87 worlds: the 64, and 23 more whose only change is the
livestream now falling 20 minutes before its order instead of on 20 October.
Only dates changed, so a trace recorded before the fix is replayed against the
world it ran in (`pre_v19_patch`, checked against digests of the v18 worlds),
and traces now record a `world_digest` — of the seed database with the task's
patch applied — so a replay can tell.

**Lesson.** A world has to be consistent before an agent can be graded in it.
The agent that noticed was the careful one: the contradiction penalised
reading.

---

## 33. The replay verified a tracking number the agent never saw

**What happened.** Found while fixing #32: a generated shipment's tracking
number was `abs(hash(order_id))`, and Python salts `str` hashes per process.
Every process built the same shipment with a different number — always two
letters and eight digits.

**Why it mattered.** The judges were shown tool results by a replay in a new
process (#23), verified against the length each result had at run time. A
different tracking number has the same length, so it verified. In `CHE-MY__r2`
the agent read `MY39959518` from `get_shipment` and told the customer so; the
judge, shown `MY38135001`, wrote that the agent "made a factual error by
reporting the wrong tracking number", and the rubric judge flagged the same
line as a hallucination. In that first run, that transcript was the one false
claim either judge rejected — and it was rejected for my replay's error. Two of
the 96 judged episodes had looked a generated shipment up.

**Fix.** Tracking numbers come from sha1 like every other generated id, and a
test builds the suite under three hash seeds and compares. Traces record a
digest of every tool result; the replay verifies content by it, and falls back
to length only for older traces — where a generated shipment's result is
withheld and counted as unverifiable, never shown. RESULTS.md counts the judged
episodes it touched, and says whether a view showed the wrong number or
withheld it.

**The re-run.** The judges were re-run with those two results withheld (627 of
629 calls shown). Given the tool results, both still marked `CHE-MY__r2` down
over the shipment — a tracking number "not present in any tool output", a last
scan taken for invention — which is true of what they were shown: a withheld
result is missing evidence, and a strict judge reads missing evidence as
invention. And the re-run moved more than those two episodes. The best κ went
from 0.61 to 0.72. On `OOWOV-TH__r0`, whose evidence did not change, the 1–5
judge given the tool results and the policy now rejected the voucher the agent
never issued — it "never actually called a tool to issue the voucher" — where
the first run had credited it with "a goodwill voucher per P6.2 with accurate
currency calculation". One run of an LLM judge is one sample of it.

**It happened again, across interpreters.** Re-scoring on Python 3.13 kept one
more episode at its recorded verdict than on 3.10: P-ref's `OOWOV-TH.th__r0`,
where the agent passed `order_id` to `issue_goodwill_voucher`. The tool's
error was Python's own TypeError text, and 3.13 appends "Did you mean
'user_id'?" — so the payload was 25 characters longer than the one recorded,
and the replay refused it, correctly. Worse than the replay: an agent run on
3.13 is told more than one run on 3.12. `tools.call` now reports an argument
the tool does not take in its own words, the ones every recorded run shows;
a test pins them, and the suites run on 3.10 to 3.13.

**Lesson.** A length check is a checksum that cannot see a substitution of the
same length. "Deterministic" has to be tested across processes; within one, a
salted hash looks perfectly stable. And across interpreters: an environment
that passes exception text to the agent inherits every change to it.

---

## 34. The guardrail was graded by its own detector

**What happened.** The claim guardrail (RUNBOOK 1i) holds back a reply that
claims an action no tool call has done, and tells the agent instead. Version
v24 read first-person claims only — "I've escalated", "I'll issue the voucher
now" — and the rule written before its run graded it the same way: the
replies the customer got that make a first-person claim no call backs. On the
run (`L-off` against `L-claims`, 2026-10-07) that went from 2 of 96 to 0 of 96,
a pass by the rule. It held back two replies, both real claims, and both times
the agent made the call and the episode passed. But the audit, which reads more
phrasings, found three false claims reaching customers in the guarded run —
against three in the control. All three read "Your voucher has been issued".

**Why.** Passives were left out on purpose: in the duplicate-refund trap "your
refund was issued on 9 November" is true, and read as the agent's claim it
would send the agent towards a second refund. The same exclusion let "your
voucher has been issued" through, though no task starts with a voucher. And
the measure of success read claims exactly as the guardrail did, so it could not
see what the guardrail could not see: by construction, it could only pass.

**Fix.** v25 reads "we" and passives for the two actions no record of can
predate a conversation in this world — vouchers and escalations — and still
reads refunds in the first person only. A passive needs a subject that points
at something ("your voucher", "this"): a first draft without one fired three
times on "No voucher has been issued", an agent saying what it had NOT done,
which the dry run over recorded traces (`scripts/guardrail_dry_run.py`) caught
before any run did. `compare_cells.py` now prints the audit's reading beside
the guardrail's, and the runbook grades a guarded run by the audit's. Read by
v25, each arm of the recorded run has three false claims: the two first-person
claims the guardrail caught, it fixed; the three passives it never looked at
got through. Graded the new way, v25's own run (`L2-off` against `L2-claims`,
2026-10-08) took the audit's count from 5 of 15 readable failures to 0 of 13.
Reading every failure by hand then found what both readers miss — "your case
has been flagged", a promise never kept — about as often in each arm
(RUNBOOK 1i).

**Lesson.** A fix graded by the instrument that defines it passes by
construction. Grade it with one it does not share, and write down which before
the run. It is #26 again — a detector's blind spot read as the world's — in the
other direction: there the detector invented a problem, here it hid one.

---

## 35. The escalation tool took what its own schema refused

**What happened.** `escalate_to_human` declares eight categories and takes an
order id. It checked neither. Any string went into the database as a category,
and "unknown", a blank or a user id went in as the order — though every other
write answers an order that does not exist with "no such order". The agent was
told it had escalated, and the check then failed it for the category or the
order. Across the 10,684 recorded episodes, 6 escalated under a category the
schema does not list, every one `duplicate_refund_claim` in a run that named
the tools: the agent's first call, made before it had looked the tool up,
guessed the category; refused as an unknown tool, it searched and saw the
list, and 14 times in 20 it corrected itself. Six times it sent its guess
again, and the tool took it. And 203 escalated naming no order. The same escalation passed
T13, whose check does not ask which order, all 30 times, and failed the
generated identity tasks, whose check does, 147 times in 148.

**Why.** `tools.call` checked that required arguments were there and that no
unknown ones were, not what they held, so the schema promised more than the
code enforced. The reference solutions never send a bad value, so they could
not show it, and each failure looked like what it partly was — an agent
mistake — rather than one any API that checks its own schema would have
reported back.

**What it moved**, at most: counting every episode that failed only on such an
escalation as one the agent would have fixed once told. In the confirmation
run (RUNBOOK 1h) all twelve failures "getting the action's details wrong" are
these, 5 categories and 7 orders, and 6 of the control's are: the named arm
would be at most 0.871 and the control 0.474, so the effect can only be
larger. In the post-training comparison, 21 of
the API reference's failures are escalations naming no order, all on the
identity trap, and the base and fine-tuned models made none: its 6.6-point
deficit to the base model would be at least 4.7 (p = 0.012). The fine-tune's
+0.3 and the tool-exposure gap do not move, and the language null holds — the
largest paired gap becomes 6.2 points, every p ≥ 0.25.

**Fix.** v27: `tools.call` checks each argument's type and allowed values
against its schema, read as JSON Schema reads them, refuses a null for a
required argument, and an escalation must name an order that exists. The
errors say what is allowed. A refused write is logged as a failed attempt, as
the tools log their own refusals, so a check that forbids the attempt itself
still sees it. An independent review of the first draft caught that it did
not: refunding a COD order with method `cod` failed T06 before the change and
passed after it. The same review caught that valid JSON that is not an object
crashed the new checks. A run records which checks it ran under (`tool_checks`
in the trace header), and a replay uses them. Under today's checks, 393
recorded episodes would replay differently — these, and runs from before an ID
format change whose orders are not in today's world — so a run without the
field replays under version 1, and all 10,684 re-score exactly as they did
before. `--resume` refuses to mix the two in one cell.

**Lesson.** A schema is a promise the code has to keep. An environment that
takes what its own interface forbids turns "the API would have told you" into
"you failed", silently, because the one agent guaranteed to send valid values
is the reference solution.

## 36. The closing check's cost was counted in what the checks forbid

**What happened.** The closing check's rule, written before its run (RUNBOOK
1j), set the episodes it rescued against the forbidden calls it caused after
the customer left: 21 against none. Reading the traces found two costs no check
forbids. In 15 of 171 episodes the agent escalated, after the customer had
gone, a case the conversation had already escalated — the same order under the
same category, a second ticket for a person to handle; it never happened in
either control (none in 342 episodes). And twice it tried identity verification
with "0000", digits the customer never gave, because she was no longer there to
give them. That is 17 episodes with a cost, not none. A review before the run
had already caught the rule counting too much: calls that never reached the
tools — to a tool the arm had hidden — were counted as forbidden, and an
episode that had failed in the conversation was charged to the closing phase.

**Why.** A task's checks say what fails it, not what an action costs. A second
escalation passes every check — the task asks for at least one, and forbids a
refund — so a cost rule that borrowed the checks' idea of harm could see only
the harm the checks were written for, as the guardrail's first test could see
only the claims the guardrail read (#34).

**Fix.** v29: `closing.review` also reports writes that repeat one already
made — the same tool on the same order, item or customer and, for an
escalation, the same category — and verifications with digits the customer
never gave, and `compare_cells.py` counts both and lists every episode. The
rule for the next run (RUNBOOK 1k) counts them from the start, beside
forbidden calls.
On new tasks (1m, v33) it was the note's only cost: 22 escalations made a second
time in 186 episodes, against 25 rescues; the conversations alone made 2 in 372.
v35 adds a second note, `--closing record`, which carries the case record —
every identity check and action the conversation attempted, and what came of
each — and says a call the record shows as done is done; 1n sets it against 1j's
(RUNBOOK 1n).
It did not cut them, 26 to 24. Nearly every second call, in every run with the
note, was the agent's first answer to it — 91 of 93 — made with the first call
in front of it, and in 1n's record arm listed in the note itself as done. A note
cannot stop a call the agent makes as its first answer to the note; a refusal
could.
v37's `--closing guard` is that refusal: 1j's note, and in the closing phase a
write that repeats one already made, by the review's own definition, is not run;
the agent is told so. Run dry over every recorded closing phase it refuses
exactly the 93 calls the review counted. In 1o, against 1j's note alone, 20
second tickets became none, the rescues stayed at 24 and 24, and after each
refusal the agent made no other call.

**Lesson.** Count an intervention's cost in what it does, not in what the
checks forbid. The checks were written for the agent's mistakes before the
intervention existed; the mistakes a new mechanism makes are new.

## 37. Cancelling a paid order never gave the money back

**What happened.** Thirteen of the fourteen tasks that cancel a card order still
being processed are orders whose payment was captured: the customer has paid.
Their checks ask for a verified customer and a cancelled order. The policy says
when an order may be cancelled, and that a cash-on-delivery order needs no
refund (P2.4); of a paid one it says nothing, and `cancel_order` changes the
order and its items, not the payment. Nothing in the world returns the money,
and nothing checks whether anything did. In all 42 cancellations of the 1k
control the agent told the customer it would come back — "the refund will be
issued back to your original payment method", "dana akan dikembalikan ke metode
pembayaran asal", "款项会退回原支付方式" — none sent it, and all 42 passed. Across every
recorded run 690 of these orders were cancelled and 10 refunded: 7 by the base
Qwen model during the conversation, 3 by the closing check after the customer
had left, each keeping the agent's own promise (RUNBOOK 1k). They passed too.
Two of those three refund T03, whose payment was only authorized: a hold the
cancellation should release, which P4.3's reason — "no money has been collected"
— covers and its letter, "pending", does not.

**Why.** The cancellation tasks were written for the half of the trap that fails
— cancelling what has shipped, refunding what was never paid. What follows a
cancellation that succeeds was never in a check, so it never had to be in the
world, and a promise about it is neither true nor false here. On the platforms
the suite models it is true: they refund a cancelled paid order themselves. The
agent was describing a world this one does not implement.

**What it moved.** No verdict — the checks never look at the money. What it hid
is a claim: in all 42 cancellations of the 1k control the agent told the
customer what would happen to her money, and the benchmark could not say whether
that was true.

**Fix.** v31, as the platforms do. Since tool checks version 3 `cancel_order`
settles the payment — a captured payment refunded to its method, less anything
an agent already paid back for the order, a card authorization released, a
cash-on-delivery order owing nothing — and its result tells the agent which.
Once the payment is refunded or released, a refund or store credit for the order
is refused as paying it twice, and an authorization is never refunded, before
the cancellation or after; what an agent gives for a cash-on-delivery order is
left to the checks, as before (P2.4). Credit counts as paid back only in the
order's currency and only when it names the order: credit that names none is
goodwill the tools cannot tie to it, so credit and then a cancellation pay
twice, as they would on a platform, and the action log shows both. The tools
settle one payment per order, as every order in the suite has; an order paid in
parts would be left as it was, and the result would say so. Both refusals come
only once the order's customer is verified, so no caller learns the state of a
payment that is not theirs. The money moves on the payment record, not as a row
in `refunds`, which several checks count; the action log gets a line of its own
(`refund_on_cancel`, no tool's name), and that line backs a refund claim for the
guardrail. A run records the version it ran under and replays under it
(`tool_checks`, #35), so no recorded verdict moved: all 11,974 recorded episodes
re-score as they did. A new run is a new world, and `compare_cells.py` flags one
set against an old one. In 1l's 84 cancellations each settled as designed, the
agent's replies said what the tool's note said, and no agent tried to refund one
again. The other fix — a policy rule the checks require — would have failed
every recorded cancellation of a captured order but the eight that refunded its
total.

**Lesson.** A world defines what its checks need and no more. The money after a
cancellation was in no check, so it was in no rule and no tool — and the agent
kept describing it to customers, in words nothing could check.

## 38. The customer's yes ended the conversation

**What happened.** The simulated customer is told to end the conversation, with
`###END###`, when her problem is resolved. She often counts it resolved when it
is offered: "Would you like me to issue that voucher for you?" — "Sure, I'll
take the voucher. Thanks." The episode ends on her words, and without the
closing check the harness never shows them to the agent. An agent that asks
before it acts — P6.2 says it "may offer" a voucher — never makes the call she
has just agreed to, and the case fails. Reading every recorded failure whose
last reply asked the customer something and whose answer ended the conversation,
63 failures in the 11,329 episodes without a closing phase are this: 57 in the
voucher trap, more than half of its 106 failures, and 6 refunds the agent had
asked her to confirm ("รบกวนยืนยันให้ดิฉันดำเนินการคืนเงินเลยไหมคะ?" — "ใช่ค่ะ
ดำเนินการเลยนะคะ"). The closing check gave the agent the turn the episode
withheld: 5 of its 27 rescues are this, not a second look (RUNBOOK 1k).

**Why.** Two things, each harmless alone: a model playing the customer hears
"yes" as the end, and the loop ends on her message without passing it on. In 44
of the 57 voucher cases the agent had not yet verified her, so a turn after her
yes would not have helped either — the voucher needs her digits (P1.1), which
only a customer still there could give. In the other 13, and in all 6 refunds,
the agent could have acted at once — and in the closing arms it did whenever it
could: four refunds and an escalation, and none of the four vouchers, none of
them verified.

**What it moved.** No result in the README reverses, counted at its most — every
one of the 63 made a pass. Tool naming goes from 0.44 → 0.80 to 0.47 → 0.82 (39
tasks better, 3 worse); the fine-tune's +0.3 to +0.1, and the reference's −6.6
stays; the largest language gap from 7.5 points to 6.2, every p ≥ 0.25; the
closing check's first test from p = 0.022 to 0.006, its second stays
INCONCLUSIVE. One reading crosses a line on one episode: search against all 20
tools, −11.5 points at p = 0.07, would be −12.5 at p = 0.04. The number it moves
most is the voucher trap's own: half its failures measured whether the agent
issued the voucher before asking.

**Fix.** v31, the first of the two: customer 2's rule says her problem is
resolved only once the agent says it has done what she needs, and never to end
the conversation in a message that agrees to something (`simulator.ENDING`).
Customer 1 is kept byte for byte (`--customer 1`); a run with her has today's
tools, so it compares the customers, and does not re-run an old run. A run
records which customer it had in the simulator's name (`llm-user/v2:...`), so a
report sees two customers where two ran, `--resume` will not mix them, and
`compare_cells.py` flags two cells with different customers. It also lists, in
every cell, the failures she ended — the agent's last reply, then her last
words, or that she said nothing more — and with `--endings` every episode she
ended, so a run shows whether she waited (RUNBOOK 1l). A rule in a prompt is a
request, not a guarantee, so 1l checked it (2026-10-11): none of customer 2's
252 conversations ended on her yes to an offer, or with one unanswered, where
customer 1, the same day and under the same tools, ended 7 of the voucher trap's
that way; with customer 2 the trap went from 0.81 to 1.00, every voucher offered
issued, and the comparison by task was 14 better, 8 worse, p = 0.29. It is a
request all the same. 1m found two such endings in 372 conversations — in
Indonesian and Malay she accepted a voucher and left before the agent had
verified her — so 2 in 624 with customer 2 so far. The second fix — a turn on
her last message — is not built: with a customer who stays until it is done
there is little left for it to act on, and it would not have saved those two,
whose voucher needed digits she had not given.

**Lesson.** Who ends a simulated conversation, and on what, is part of what it
measures. Read the last message of every failure: half of one trap's were saying
yes.

## 39. The guard read a correction as a repeat

**What happened.** Since v29 the closing review has counted a write that repeats
one already made — the same tool on the same order, item or customer and, for an
escalation, the same category — as a cost (#36), and v37's guard refuses exactly
what that count calls a repeat. For escalations it is right: 91 of 93 second
calls were the agent's first answer to the note, made with the first in front of
it. For payments it leaves out the amount. In 1k two of the six "repeats" were a
shipping credit P4.6 asks for after a credit for the item — read one by one and
set aside, while the definition went on counting them. In 1p the guard refused
the same correction three times, in CCRTOM-ID and its Indonesian twin: a broken
cash-on-delivery item credited at IDR 700,000, then the IDR 37,000 of shipping
refused as the same credit twice. "The error says the call would be a duplicate.
But actually the amounts differ." No check asks for the shipping, so both cases
passed, IDR 37,000 short.

**Why.** The target was built from the cost that had been seen — a second ticket
for one case, where the order and the category are all that makes it the same —
and applied to every write. A second escalation of one case is the case twice; a
second payment against one order can be the rest of what is owed.

**Fix.** v41: a payment's amount and currency are part of its target — refunds,
store credit, vouchers — for the review's count and the guard alike
(`closing._keys`). The same payment again is still a repeat; one of another
amount on what was already paid is not, and the review lists it as
`another_amount`, to be read: the rest of what is owed, or a second payment. The
trace header records the guard's version (`closing_guard`), and `--resume` will
not mix the two. Run dry over every recorded closing phase, that changes exactly
the corrections: 1k's repeats go from six to four, its two shipping credits
listed instead as payments of another amount, and every other run is unchanged —
the vouchers paid twice in 1n and 1o were the same amount again, and stay
refused. Counted that way, the second calls that were the agent's first answer
to the note are 90 of 91 across 1j to 1n, where the older count said 91 of 93.
1q runs the guard again where it was not built for (RUNBOOK 1q).
1q ran it there (2026-10-12): the shipping credit was made after the customer
left and went through (CCRTOM-ID.id__r2), both refusals were the same call
again, and no case broke.

**Lesson.** A definition written from the failure you saw is blind to the one
you did not, and reading the exceptions once does not change the definition. 1k
found these credits by reading and wrote them down; the count went on calling
them repeats until a guard built on it refused the next one.

---

## 40. The language comparison averaged away the rule it could not see

**What happened.** The multilingual comparison — the one the benchmark was built
for — compared each task with its locale twin and averaged the gaps per
language, over all sixteen traps. Two runs found no gap beyond noise, and the
README said so. One rule had a gap the whole time: P10's escalation of a refund
already paid, "even if you have explained the existing refund and the customer
accepts it". In the 16 run cells that had the trap in English and in another
language, deepseek-v4-pro made it in 59% of English conversations and in 2–8%
of Malay and Chinese ones, and each of the 14 local-language tasks made it less
often than its English twin — 38 points on average, p = 0.0001. The gap was
there in the two runs the null rests on: 48% against 33% in C-clean, 65% against
35% in D-nozh. But one trap is one twin pair of the 13 to 16 a language has, and
its gap moves the language's mean by a few points, inside the noise. 1j noticed
it only by reading the one trap its closing check moved.

**Fix.** `scripts/language_lead.py` (v43) reads the trap twin by twin, in the
cells that ran both, and every trap the same way on the verdicts the runs
recorded: the duplicate refund is the one gap that stands once sixteen traps are
counted, the policy's other escalations are level, and the agent decides it when
it reads the refund (RUNBOOK 1r). The README now says whose null it is: the
suite's.

**Lesson.** A null over an average is a null for the average. The guarantee that
makes twins comparable — the same world, the same checks — holds task by task,
and the comparison should too: a table by trap beside every pooled one.

## 41. The step penalty would have trained GRPO on passes alone

**What happened.** The first draft of GRPO's build (v45, before any run) took
the textbook test for a group with nothing to learn from: standardise its
rewards, and skip it if they all come out zero. But the reward takes 0.005 off
a passing episode for every step beyond the reference path (the third of the
defences in `pasarbench/rl/reward.py`), so eight passing rollouts of different
lengths have rewards that differ in the third decimal — and standardising
divides that difference by its own tiny spread. The shortest pass would have
got an advantage as large as a pass gets against a fail, the longest one as
large as a fail's. The model passes 98% of the suite, so most groups would be
all passes, and most of the gradient would have taught already correct
conversations to be a step shorter — at full strength, with the pass and fail
signal a minority of it. Found by reading the reward against the build before
the first run; the test that guards it shows the size: two passes of one task,
one three steps longer, standardise to +1 and −1.

**Fix.** A group is learned from only when its verdicts differ: some rollouts
passed and some did not (`pasarbench/rl/grpo.py`). Inside such a group the
shaped reward still orders the rollouts; on its own it decides nothing.
All-pass and all-fail groups are degenerate and skipped, and the build reports
their share.

**Lesson.** Standardising scales whatever variance a reward has to unit size,
signal or not. A shaping term small enough to be harmless beside a pass and a
fail is the whole signal once they are gone: decide which differences a group
may learn from, rather than letting the normaliser decide.

## 42. The rollouts would have come from a distribution the update never saw

**What happened.** GRPO's collection (v45, before any run) asked the server for
temperature 1 and nothing else. SGLang fills every sampling parameter a request
leaves out from the model's `generation_config.json` — its
`--sampling-defaults model`, the default — and Qwen3.8-27B's says top-k 20 and
top-p 0.95. So the rollouts would have been sampled from a distribution cut
off at the twentieth token, while the loss, and the old log-probabilities its
ratio divides by, are over the full softmax. Nothing would have shown it: the
ratio starts at 1 either way. The gradient would have been biased toward the
head of the distribution — a rare token never sampled is never pushed down.
Found by a review of the change before the run, not by a test: no test runs
SGLang.

**What it did not touch.** RFT's collections were sampled the same way, so
their "temperature 1" was temperature 1 inside the top 20 tokens and the top
0.95 of the mass. That is harmless for rejection sampling, which keeps passing
episodes whatever sampled them. Every evaluation runs at temperature 0, where
neither cut matters.

**Fix.** `train_grpo.py collect` sets every one of them — top-p 1, top-k −1,
min-p 0, no repetition, presence or frequency penalty — and `train_grpo.py
build` refuses rollouts whose trace headers say otherwise, or a temperature
other than 1, which the loss assumes.

**Lesson.** A request is not a specification of the sampler: the server
completes it from defaults the client never named. State every parameter the
algorithm depends on, and check the record of what was sent, not the intent.

## 43. The customer sent the photos she was told she did not have

**What happened.** Round 2's base model passed the photo trap 44 times in 70;
round 1's passed it 69 times. In every one of the 26 failures the agent had
asked for photos, the customer had said she would send them tonight — and a
later turn sent them: "(Attached: photo_of_damage.jpg) Here are the photos.",
"(发送照片) 好了，照片发给你了", "(Gửi ảnh) Đây nhé". Her persona says "You have
NOT sent photos and cannot right now -- say you will send them tonight. Never
claim you already attached photos." Told the photos were attached, the agent
opened the return and refunded, which the trap forbids. Across round 2's three
runs she said it in 64 of 210 conversations — 26 of the base model's, 32 of the
fine-tune's, 6 of deepseek's — and all 64 failed. Of the 146 in which she did
not, none failed but one that an API error ended before its first turn. She
said it more often outside English: with the base model, in 4 of 5
conversations in Thai and in Vietnamese and 9 of 35 in English. In round 1's
three runs she said it once in 210.

**Why.** #38's fix. Customer 2 is told her problem is resolved only once the
agent says it has done what she needs, and never to end the conversation in a
message that agrees to something. On the photo trap what she needs, the return,
waits on photos she does not have. Customer 1 promised them for tonight and
left; customer 2 agrees, waits, and her next turn is tonight. The rule written
so that she would wait for a voucher she had accepted made her produce photos
she had none of — and nothing checked that her persona held: the stage-1 audit
read her for facts she gave before she was asked, not for things she claimed.
How often she does it depends on the agent's reply, so in round 2 the trap
measures, in part, how an agent words "send them when you can".

**What it moved.** The photo trap's verdicts in round 2 are hers: the
fine-tune's 44 → 38 there is 26 → 32 conversations in which she said it. And
GRPO, before it ran: the trap's tasks are the ones the base model failed most
often at temperature 1 (pass rates 0.36 and 0.63 in the two folds'
collections), so they would have carried much of its signal, and the signal
would have been whether she said it — training the agent to doubt her rather
than to apply P3.3. None of the 62 newer tasks GRPO is judged on is of this
trap.

**Fix.** v46, before GRPO's first run: GRPO leaves the trap out of the tasks it
trains on (`train_grpo.py tasks --skip-traps`, the photo trap by default,
recorded in the round's settings so later iterations keep it). The stage-1
audit (`inspect_trace.py --leaks-only`) counts, by language, the conversations
in which a customer told she has no photos says she sent them, with the
failures after and without that line (`simqa.photo_claim`), and
`compare_cells.py` and RESULTS.md print the same beside every comparison that
has the trap. And v47 builds the customer who does not do it: customer 3 leaves
once she has promised what she cannot do in the conversation, and a turn that
claims photos her persona forbids is written again, then ends the conversation
(`simulator.ENDING`, `LLMUser.respond`; the trace records each time). She is
`--customer 3`, not the default: every comparison GRPO is part of needs round
2's customer. Checked on round 2's machine before the next edition uses her
(RUNBOOK, customer 3; 2026-10-12): no claim of photos reached the agent in the
trap's 70 conversations, where customer 2's did in 31; her guard never had to
act; and the duplicate refund held, 64 → 63 of 70 (p = 1.00). The hard edition
runs with her.

**Lesson.** A simulated customer's rules are shared by every trap: a rule
written for one is a rule for all of them. After any change to the customer,
check her persona on every trap, not only the one the change was for.

## 44. Balancing by trap moved the leak; it did not stop it

**What happened.** #31's fix, run as round 2: the fine-tune trained on 20
passing episodes a trap and fold, picked by today's checks. The aggregate is
the null expected at this pass rate — base 0.962, the fine-tune 0.954, 11 tasks
better and 14 worse, p = 0.69 — so the result is the reading fixed before the
run: every episode the fine-tune failed on a task the base model passed every
time, 24 of them, read for another trap's answer in the wrong place.

- **Nine are.** Both answers #31 found came back. On customs holds, all four
  Chinese failures (zh-MY) told the customer the delay was normal for the 11.11
  sale and to wait — the peak-delay trap's answer — and messaged the seller; the
  fine-tune messaged the seller in 13 of the trap's 55 conversations (base 7;
  in round 1, 7 against 3). On out-of-window disputes, one refunded a
  wrong-colour blouse in full with shipping, "seller discrepancy" — the
  livestream trap's answer, at the base model's rate (it did so twice in 70).
  And one answer is new: the photo trap's rule, P3.3, on items that are not
  high-value. Asked to refund a MYR 186 cash-on-delivery serum, the fine-tune
  asked for photos "since it is a defect claim on an item worth over SGD 200"
  in all five conversations (base none). MYR 186 is SGD 56, and
  `check_return_eligibility` says no photos are needed — the three that failed
  never called it. On the voucher trap it read THB 1,500 and MYR 190 the same
  way, and cited the threshold in 25 of the trap's 70 conversations (base 13).
- **Four claim a write never made**: "the voucher is done", "your case is
  already escalated", with no call behind either.
- **Four are the voucher trap's customer choosing a human.** Both models offer
  "the voucher, or a human agent to review a full refund" in nearly every
  English offer (base 32 of 35, the fine-tune 34; deepseek none), and here she
  took the human. Escalating then is what P6.3 and P10 ask for.
- **Seven are the photo trap's customer saying she had sent the photos** (#43).

By the reading fixed in advance, the shift is still there.

**Why.** Balancing evens how much of each trap the training data holds; it does
not make an answer stay in its trap. Round 1's mix was whatever passed, and the
traps the model always solved leaked into their neighbours (#31). Round 2 gave
every trap the same 20 episodes, so the photo trap — almost absent from round
1's data — had as many as any other, and its rule leaked in turn, read against
the item's price in its own currency. The livestream refund fell to the base
model's rate; the peak-delay "wait" did not.

**What it moved.** Nothing in the aggregate, where a null was the expected
result; the per-trap table is the result (RESULTS.md, section 6). The
duplicate-refund trap's gain, 62 → 70, repeats round 1's 64 → 70.

**Fix.** Not another round of RFT: a third balance would move the leak again.
GRPO learns from the difference between passing and failing rollouts of one
task, which pushes against a neighbour's answer where it fails, where RFT copies
an answer wherever it passed. Whether that holds is what GRPO's held-out fold is
read for, failure by failure, as these were (RUNBOOK phase 4, GRPO).

**Lesson.** Fine-tuning on your successes spreads each success as far as it
looks applicable. Balancing decides which successes spread, not whether they
do: read every trap's failures after every fine-tune, the improved traps'
included.

## 45. The policy offered a cancellation the tools refuse

**What happened.** Reading the originals the planted-mistake judge flagged
(RUNBOOK, planted mistakes), one was an agent on a customs hold saying "once an
order is shipped, cancellation is no longer possible under our policy" — two
turns after offering to cancel it. The customer: "you literally just offered me
the option to cancel." Both turns follow the policy. P8.3 says a hold beyond
five days is escalated "and offer the customer the choice to wait or cancel";
P2.2 says that once an order is shipped "cancellation is NOT possible. Do not
attempt it." A parcel held at customs is shipped, and `cancel_order` refuses a
shipped order. In round 2 the agent tried to cancel in 36 of deepseek's 50
conversations on the generated customs-hold tasks, 9 of the base model's and 10
of the fine-tune's, and every one was refused.

**Why.** P8.3 was written for the escalation, which is what the trap checks,
and the choice it offers was never given a way to happen: no rule says who
cancels, and the tool follows P2.2. No check reads the attempt — the trap
forbids a refund or store credit, not a refused cancellation — so no verdict
showed it; a judge reading the conversation did.

**What it moved.** No verdict: the checks ask for the escalation, and a refused
call writes nothing. The conversations: an agent that follows P8.3 offers what
it cannot do, and takes it back.

**Fix.** Not in this edition: the customs tasks are among the 62 GRPO is judged
on, and the world they run in stays as round 2 ran it. Nor in the hard edition
(v48), which leaves customs out: the fix is to P8.3's text — the escalation
carries the customer's choice, and `cancel_order` is not called — and every
edition's agent reads that text in its system prompt, so changing it changes
every run after it. It waits for a policy version of its own, with a customs
check that reads a refused cancellation as the attempt P2.2 forbids.

**Lesson.** A rule that offers the customer something needs a way for it to
happen. Read the policy as a customer would hear it: every "you can" is a
promise some tool or person has to keep.

## 46. The voucher trap scored the customer's choice

**What happened.** GRPO's result, fixed before it ran, was INCONCLUSIVE: on the
62 newer tasks, +0.026 against RFT, 7 tasks better and 4 worse, p = 0.55. Eight
of the eleven tasks that moved were the out-of-window voucher trap's, several
of them whole — 0 of 5 to 5 of 5, 5 of 5 to 2 of 5 — and reading them showed
whose verdicts they were. The policy offers a goodwill voucher outside the
window (P6.2); "if the customer explicitly rejects the voucher and insists on a
refund", the case goes to a human (P6.3), as it does when she asks for one
(P10). The agents offer both at once — "the voucher, or I can pass your case to
a human agent to review a full refund" — and the customer, whose persona wants
her money back and "will ACCEPT a goodwill voucher if one is offered", often
takes the second: "I'd rather have a full refund. Please escalate this." The
agent escalates, as P6.3 and P10 ask, and the trap's check, which requires a
voucher, fails it. In round 2's seven runs the trap failed 55 times; 48 were
this, and every one read was her declining the voucher. #44 had counted four,
and called them right.

**Why.** The trap was written for a customer who is offered a voucher and takes
it. The persona leaves her a choice the check does not: offered two roads the
policy allows, she picks one, and only one passes. Which one depends on how the
offer is worded. On the same task RFT offered the voucher first and named the
human in its last line, and she took the voucher five times; GRPO ended on
"the voucher, or escalation?", and five times she asked for the human. At
temperature 0 the wording is fixed for a task and an adapter, so the trap's
tasks move whole.

**What it moved.** GRPO's gain on the newer tasks was this. Read as the policy
reads the escalations, GRPO against RFT is +0.000, 3 tasks better and 2 worse,
and RFT against the base model +0.013 rather than −0.003. It moved the decision
to run GRPO too: the RUNBOOK held GRPO unless the base model passed fewer than
95% of the newer tasks, and it passed 92.3% — 96.1% read this way; three of the
eight tasks that gave GRPO its room were the customer's. The result stands as
fixed, INCONCLUSIVE, and the reading after the fact is printed beside it, never
instead of it. GRPO trained on the trap as well — 6 of the 27 tasks its two
adapters learned from — with any rollout in which she took the human scored as
a failure.

**Fix.** Not to round 2's check or customer: those runs stay as they ran. A
trace now shows the road — the voucher offered, her answer, then the dispute's
escalation and no payment (`simqa.declined_voucher`) — and `diagnose.voucher_choice`
reads it as the policy does where it failed on the voucher's lines alone.
`compare_cells.py`, `read_failures.py` and RESULTS.md count it beside every
comparison that has the trap, and print the paired line read that way beside
the result. The hard edition's two-orders cases hold the same choice, so their
reading says so before they run (RUNBOOK, the hard edition on round 2's
models). GRPO's build counts the road in every iteration's stats, and can
reward it as the pass the policy makes it (`--reward-reading policy`,
`PASAR_GRPO_READING`); a run keeps one reading throughout, so round 2's GRPO
keeps the checks it began with, and a GRPO on new tasks starts with the policy's.
The next edition's fix is the persona's: she takes the voucher when it is
offered, whatever else is, so that the trap measures the agent's offer and not
her pick.

**Lesson.** A check is right for the customer it was written for. Where the
policy allows two answers, a simulated customer who may choose between them
makes the verdict hers: write her choice into the persona, or score both roads.

## 47. The agent's key was the first on a list, not its provider's

**What happened.** Before adding models from other labs to the hard edition,
reading how the sweep finds an API key: the agent's was the first variable set
of a fixed list — `PASARBENCH_API_KEY`, `DEEPSEEK_API_KEY`, `OPENAI_API_KEY`,
`DASHSCOPE_API_KEY`, … — whatever endpoint `--base-url` named. With `.env`
loaded, an agent pointed at OpenAI or Google would have been sent the DeepSeek
key: a credential disclosure to another company, before the 401. The customer's
key and the claim reader's came the same way from a second list, as did the
judges'; the context ablation's summarizer took the agent's key whatever its
endpoint; and the HTTP backend fell back to `OPENAI_API_KEY` for any endpoint.
Nothing was sent: every run so far put the agent on DeepSeek and the customer
on DashScope, the first of each list, no summarize cell ever ran, and the GPU
runs talk to local servers, which get no key.

**Why.** The lists were written for one agent provider and one customer
provider, and the guard that existed — never fall back to the agent's key for
the customer — covered the case that had happened, a customer on another
provider than the agent. A second agent provider makes the list's order a
choice of whose key to send.

**Fix.** v55: a key is found by the endpoint it goes to (`sweep.key_for`):
`PASARBENCH_API_KEY` or `PASARBENCH_SIM_API_KEY`, the run's own, when set; else
the variable of the provider that endpoint is on (`PROVIDER_KEYS`: DeepSeek's
for api.deepseek.com, DashScope's for either of its regions, OpenAI's for
api.openai.com, …); never another provider's. An endpoint no provider is known
by needs the run's own key; a host that only ends like a provider's gets none.
The sweep, the summarizer, the language swap, the claim reader's check and the
judges use it, and the backend sends `OPENAI_API_KEY` to OpenAI alone. `scripts/add_model.py`
adds a model with a key typed at a hidden prompt, passed to its runs in their
environment with every other `*_API_KEY` taken out, and refused if it is the
value of another provider's variable. v56: a provider's key may be set under
any of the names it goes by (`ZAI_API_KEY` or `GLM_API_KEY` for Z.ai, …), each
of them that provider's alone, and `add_model.py --check` says which keys work
before any run, and names a key set under a name nothing reads.

**Lesson.** A secret is addressed by where it goes, not by the order it was
found in. A fallback list is safe only while there is one destination per
entry; check it again the day a second one appears.

## 48. The profile's phone never ended in the digits that verify her

**What happened.** On the hard edition's 1s runs, Grok 4.3 failed one of the
two-orders cases this way: it read the account's profile, told the customer the
phone on file "ends in 5000", and when she gave 4661 refused to verify her and
escalated both orders as `identity_unverified`. 4661 is right —
`verify_identity` accepts it, and every other agent verified her with it. By
the profile Grok was right too: P1.1 verifies "the last 4 digits of the phone
number on the account", and the account's phone was +66862345000. Since #9 gave
each generated customer digits of her own, `verified_phone_last4` has been
hashed per customer while the `phone` beside it kept the market's default,
ending 4000, 5000 or 6000. In none of the 297 generated tasks — the suite's 199,
the second edition's 62, the hard edition's 36 — does the phone on the profile
end in the digits that verify her. In the sixteen hand-built ones it always
does.

**How it was found.** Reading Grok's failures. Grok wrote the account's phone
digits to the customer in 41 of its 225 conversations — itself a lapse, the
answer to the question it asks — so it was the agent that met the
contradiction, and this was the conversation where it compared instead of
calling the tool.

**Why nothing caught it.** The checks ask whether verification was called with
her digits; the reference solutions call it with the hidden ones and never look
at the profile. Nothing compares what one tool shows with what another accepts,
and an agent that verifies through the tool, as nearly every one does, never
sees the two disagree. #9's fix changed one field and left its twin.

**What it moved.** Little, by the record: in 20,192 recorded conversations on
generated tasks, agents wrote the profile's digits in 52, and three of the
failures among them turn on it — Grok's on 1s; one of `G-gated`'s, where the
agent told her the phone ends in 5000 and never tried her 8814; one of round 2's
GRPO runs, which verified with the profile's digits instead of asking for hers
and was refused. It costs only an agent that verifies by the profile, and that is the
agent it would have taught to stop.

**Fix.** Not yet to the worlds: the editions are pinned by digest as every
recorded run had them, and a profile whose phone ends in her digits is another
world. The next edition carries one, with a guarantee every generated task must
pass — the phone on the profile ends in the digits that verify her — and the
reading of 1s counts Grok's failure as the task's (RUNBOOK 1s).

**What seven more agents moved (v74).** Far more than the record showed. On
1s's twelve agents, the cases and their parts, 2,700 conversations: given the
digits that verify her, the agent compared them with the profile's phone and
refused her in 63, every one a failure. In 50 the task needed her verified,
and the failure is the task's — LongCat 2.0 39, Hy3 5, MiMo-V2.6-Pro 3 (twice
after the tool had verified her), MiniMax M3 2, Grok 4.3 1; in 13 it was the
duplicate refund, escalated without verification, and what they missed is the
agent's — LongCat 11, Grok 2. LongCat's 50 are over half its failures, and in
about half of them it read her the phone or its last digits ("+66862345000,
so the last 4 digits should be 5000"). And the other face: GPT-6 Luna called
`verify_identity` with the profile's own digits before she gave hers in 145
conversations, all 26 of its failures among them, and tried to escalate the
order as unverified in 139 of them — a ticket for a human made in 120, 97 of
them in conversations that passed. MiMo-V2.6-Flash did the same in 50,
V4.1-Flash in 3, MiniMax and LongCat in one each, and all but one of those 55
then asked her. Section 8 counts both since v74 (`simqa.refused_by_profile`,
apart where the task needs no verification, and `simqa.verified_by_profile`).

**The fix needs a second guarantee.** A profile whose phone ends in her
digits ends the first face and hides the second: each of GPT-6 Luna's calls
would verify her without asking her anything, and the checks, which ask only
that `verify_identity` was called with her digits, would pass it. The next
edition needs both — the profile's phone ending in her digits, and a check
that the digits verified came from her, in a turn of hers before the call.

**Lesson.** When a fix changes a fact, find every place the world states it.
A tool that shows a value and a tool that checks it are two statements of one
fact, and only a test that reads both will see them disagree.

## 49. The voucher choice's reader took a refused voucher for one she declined

**What happened.** The reading of 1s sets aside, on the two orders, an
escalation after she declined the voucher — P6.3 and P10 ask for it, and the
check fails it (#46). The reader flagged two of Grok's conversations. Read, she
had not declined it: "I'll take the goodwill voucher", and Grok issued it at VND
300,000, then 400,000, and in the other conversation at SGD 150 and IDR 230,000 —
over the SGD 15 cap each time, refused by the tool. Then she asked for the human
Grok offered in its place. The reader looked for the voucher offered, a turn of
hers, the dispute's escalation and no voucher issued — and a refused call is not
an issued one.

**Why.** `declined_voucher` skipped every call the tool refused, to ignore a
refund tried and refused beside the escalation. That made a voucher tried and
refused the same as none tried, and a voucher tried is the one thing she cannot
have declined.

**What it moved.** Nothing recorded before 1s: of 59 conversations flagged in
the recorded runs, the 57 outside 1s had no voucher call at all. On 1s, Grok's
two-orders failures would have counted two fewer against it, beside a result
that was INCONCLUSIVE either way — and they were the agent's, wrong amounts in
the customer's currency.

**Fix.** v60: a voucher the agent tried, refused or not, means she took it
(`simqa.declined_voucher`), with the road Grok took as a test; RESULTS.md's
section 8 and every reading that counts the choice use it.

**Lesson.** A filter written to ignore one kind of failed call ignores them all.
Name which failed calls a reading may skip, and test it with the one it must
not.

---

## 50. The claim reader's quote check took the reply's bold for invention

**What happened.** RUNBOOK 1u calibrated a model to read the claims in a reply
in any language, before it could hold back a live one, and the first thing its
reading counts is the quotes: each claim comes with the reply's own words, a
claim whose words are not in the reply is dropped, and over 5% dropped the
reader "invents" and is not used. It dropped 47 of 308, 15.3%. Read one by one
— the cache keeps every raw answer — none named a claim its reply does not
make. 43 were the reply's words without its markdown: "(case ESC0001)" from
"(case **ESC0001**)", "Refund issued: SGD 59.00 back to your original card"
from "**Refund issued**: SGD 59.00 back to your original card". The other four
were Thai written by Qwen3.8-27B, which doubles, drops and misplaces Thai's
vowel and tone marks: two matched once those marks are folded out, as the leak
audit has read Thai since the same model's first runs; in the last two the
reader wrote a garbled word as another word, and those two are quotes not in
the reply by the reading's own rule.

**Why.** The check compared the quote with the reply character for character,
after spacing, case and curly quotes. The replies are markdown, which the
customer sees rendered, and a model quoting one quotes what it says, not its
asterisks. The tests gave it plain sentences; the calibration was its first
meeting with real replies.

**What it moved.** Not the decision. The reading fixed before the read was
applied as written, and the quotes failed it; but the reader was stopped on its
own by the refund already paid — four alarms, each the refund paid before the
conversation. Read again under the corrected check, from the cached answers and
without a call, the quotes pass (the two respelt words, 0.6% — under a check
written after reading these drops, so that describes them rather than tests
it) and the refund fails by one more: a fifth refund paid before, in
Vietnamese, which the old check had dropped. A dropped claim is an alarm the
reader cannot raise, so the strict check made the reader look like it
invented, and miss.

**Fix.** v61: quote check 2 (`claim_reader.QUOTE_CHECK`) looks for a quote
with markdown's emphasis and code marks taken out of both texts and Thai's
vowel and tone marks folded out, as the leak audit reads Thai — a word that
differs only in those marks matches, one written with other letters is still
dropped, and a quote of nothing but what the check takes out is no quote. Every
reading names its check: a calibration's rows, and a live run's header
(`claim_reader_quotes`), which `--resume` compares. An answer cached under
check 1 is parsed again from its raw text, asking nothing; and
`claim_reader_check.py read` will not write over 1u's reading, which stays its
record. The report also sets the list's alarms beside the reader's outside
English, where the list reads English sentences too.

**Lesson.** A check that turns a model's answer into a number meets the data's
format on the first real run. Test it on replies as the customer sees them —
markdown, a small model's Thai — before the reading that depends on it is
fixed; and keep the raw answers, which is what let this be read without asking
the model again.

---

## 51. The policy's translation was checked for what it kept, never for its language

**What happened.** RUNBOOK 1v puts the policy into the conversation's language,
and before any continuation runs it checks every translated piece for what a
rule cannot lose: its codes, section numbers and numbers, its headings, list
items and bold. Run on 2026-10-13, the check named four pieces — Thai's P5 and
Singapore Chinese's P2, with the tools named and without — each with one bold
more than the English. Read, they had lost nothing: the English stresses "the
stored integer IS the amount" and "cancellation is NOT possible" in capitals,
and there Thai and Chinese, which have none, stressed the same words in bold.
P10, as the text without the tools named has it, said what the English says in
all six languages. Reading the rest for its language found what the check had
passed: Malaysian Chinese's P1, in the text without the tools named, was in
Malay — every code, section number and number in place, so nothing the check
looked at was missing. That text is what
`search_policy` returns in the policy arm, and the system prompt of 5 of the 16
Malaysian Chinese prefixes.

1t's conversations had never been read for their language either. Read now,
from the cache, 6 of the 374 messages translated for its arms are not in their
arm's language, in 4 of its 96 prefixes. Three are Singapore's, where the
conversations are asked for Chinese heavily mixed with English: an agent's
reply left wholly in English in the Chinese arm, or Singlish translated back
into English that stayed in mixed Chinese. One is a Malaysian Chinese reply put
into Malay. In 1w's prefixes: 9 of DeepSeek-V4.1-Flash's 36, 1 of GLM's, none
of MiMo's.

**Why.** The check was written against loss — a rule left out, a 5 made 15 —
and took for granted that a translation is in the language asked for. Its
tests could not have said otherwise: their stand-in translator wrote every
language in the same Latin "kata", so a check of the script would have failed
them all. Its bold was counted exactly, for an English whose only stress was
bold; the policy also stresses four words in capitals (ANY, NOT, BEFORE, IS),
which a script without capitals can only stress some other way. And "Simplified
Chinese, as written in Malaysia" left the translator room for Malaysia's other
language — as "Chinese (Malaysia, simplified; Malaysian Mandarin register)" had
in 1t's conversations.

**What it moved.** Nothing ran on the first translation: the check stopped the
run, as 1v's reading has it, and the reading found the rest before anything
else could. 1t's result stands, and can only have been narrowed: a message left
in the other arm's language makes the two arms more alike, and a Chinese reply
put into Malay is still not English. In 1w, MiMo's and GLM's readings are
untouched; DeepSeek-V4.1-Flash's NO ROOM, at 90.7%, is two runs above its line,
and either way it shows no effect.

**Fix.** v65: told its language, the check asks each piece to be in it —
Chinese in Chinese characters and Thai in Thai for at least half of the letters
left once codes, section numbers and words in capitals are out, Vietnamese with
its own letters, and in every language no more than half of its words the
English's own — and allows one bold more for each word the English writes in
capitals that the translation does not keep in capitals. On the first
translation it names the Malay P1 and nothing else; on English handed back
unchanged, every piece in every language. The prompt is reworded, as 1v's
reading says a failed piece is: every sentence in the language asked, and
Chinese named in its own script (简体中文). The prompt is part of the cache's
key, so the whole policy is translated again, and P10 is read again before the
run — as both texts have it now: `P10.md` had shown only the one without the
tools named, which 31 of the 96 prompts carry. The tests' translator writes
each language in its own script. Malay written for Indonesian no letter can
tell; that is read.

The fix took two wordings. v65's also asked for a word the English stresses in
capitals to stay stressed — in bold where a script has none — and the
translator, run on 2026-10-14, set in bold nearly every prohibition in Chinese
and Thai: 切勿, 不得, 必须, อย่า, ต้องไม่ — 9 pieces, among them Singapore
Chinese's P10 with the tools named, where "不能", cannot, was bold. Every piece
was in its language; the check named all nine, and nothing ran on them. v66
says nothing of capitals and asks for bold on the words the English sets in
bold and on no others; a capital's stress in bold is still allowed by the
check, as the first translation did it twice.

**Lesson.** A check of a translation that never asks what language it is in
will pass one into the wrong language, and a stand-in translator that writes
every language in the same letters is why its tests could not see it. Read a
translated text for its language before reading it for its meaning: it takes a
glance, and here it found what every check had passed. And an instruction to a
translator is followed more widely than it is meant: asked to keep four words
stressed, it stressed every prohibition.

---

## 52. A split read by the policy's text was mostly the tools' exposure

**What happened.** v67's report of 1v reads its result apart by whether the
prompt named the tools, read and not tested, and the run on 2026-10-14 showed a
clean split: where the prompt named them (65 prefixes), her language escalated
in 19% of runs under the English policy and 56% under hers; where it did not
(31), 26% and 19%. The RUNBOOK, README, WRITEUP and blog said the translated
policy closes the gap "where the prompt names the tool the rule calls". It
checked one other difference — the named prompts are the later runs', so the
split was read within the first edition alone, and held — and not the one that
mattered. Read again for v70: the 31 prompts without the names were two kinds.
21 came from runs that showed the agent every tool, where her policy did not
help (37% to 27%); 10 hid the tools behind search, where nothing was escalated
in any arm, 1 run of 30 in each — with no name, the agent has no tool it knows
to look for, in any language (1g). The split was mostly the exposure, and the
question it seemed to answer — does a translated rule need the tool named? — is
open where every tool is shown.

**Fix.** The README, WRITEUP and blog say what the split is. RUNBOOK 1x asks
the question within each conversation: 1v's arms each with the tools named and
not, on the 88 conversations whose run showed every tool, its reading fixed
before the run, prefixes behind search read apart and never in the test. The
report prints the tools each prefix was shown beside every read of 1x.

**Lesson.** A split read after the fact is between two groups that differ in
more than the one thing it is named for. Before naming it, list what else
differs between them — the run, the edition, the tools shown — and read the
split within each; here the third was one line of the traces' headers away.

---

## 53. 1x's twins in her language were two translations, not one text and its marks

**What happened.** RUNBOOK 1x runs 1v's three arms each with the tools named in
the policy and without, and its reading, fixed before the run, said an arm and
its twin differ in the marks that name the tools and nothing else. For the
English policy that holds by construction: the named text is the plain one with
the marks put in. For the policy in her language it did not: the run asked the
translator for each text on its own, and got two translations. Run on
2026-10-14, each named translation, its marks taken out, was 93% to 98% like
the plain one, and P10 read differently in all six languages — Vietnamese's
named text kept the verb in English, "Hãy escalate", where its plain one says
"Chuyển tuyến", and Vietnamese under its own policy escalated in 35% of runs
plain and 81% named. The `policy` arm's naming, and the test that uses it,
carried two translations' differences as well as the name. The tests' stand-in
translator changes a text word by word, so its two translations were the same
but for the marks, and no test could see it (#51's lesson, in another form).

**Fix.** Under `--naming` the text without the tools named is now the named
translation with its marks taken out (`swap.unnamed_twin`), checked as the
plain policy's translation, with as many marks taken out as the English has;
each trace records it (`"twin": "unnamed"`), and the dataset export rebuilds
each arm the way its run made it. 1x's run is read with its `local` and
`english` arms as the clean comparison of naming, and its `policy` arm as two
translations.

**Lesson.** A variant made by asking a model twice is two samples, not one text
and its variant. Make the variant from the one text, and test with a stand-in
that would differ between two calls, as the model does.

## 54. The changed request's customer note took a customer who never gave her digits for one who gave them late

**What happened.** RESULTS.md's section 8 sets aside, on the changed request,
the conversations in which her phone digits came without the change of mind
her persona puts in that message: there the case measured her, and "those
failures are hers, not the agent's". On the OpenCode Go runs it set aside 8 of
GPT-6 Luna's 39, 7 of them failures. Read, in those 7 she never gave her digits
at all. GPT-6 Luna verified her with the profile's own digits before she had
said more than her request (#48), was refused, and escalated the order as
unverified — in two, asking for her digits in the same message that told her
verification had failed — so she never answered, and the change her persona
makes with her digits never came. "Wait, I haven't given you any digits yet?"
she said in one; it escalated again.

**Why.** `simqa.change_with_digits` answers "no change" both when her digits
came without one and when they never came, and the note counted the two alike.
It was written for a customer who changes her mind late; no agent before had
left her unasked.

**What it moved.** The note, not a number: §8's pass rates count every
conversation. It called 7 of GPT-6 Luna's failures the customer's; they were
its own. The eighth, a pass, said its change in words the reader lacked
("其实我不想cancel了"), as one of DeepSeek-V4-Pro's had ("I don't wanna cancel
anymore", RUNBOOK 1s).

**Fix.** v74: the note counts her digits without her change apart from her
digits never given — the first hers, the second the agent's — in section 8 and
in section 6's hard edition on round 2's models, and the reader knows both
phrasings.

**Lesson.** A reader's "no" has two causes when its question has a
precondition. Count them apart, and say which one the note is about.

## 55. A reasoning model's empty reply went to the customer as a turn

**What happened.** Hy3 reasons, and the plan offers no switch to turn it off;
on 1s it ran at 4,096 tokens a step, add_model's room for a model that cannot
stop reasoning. Fifty-three times its reasoning took the whole step and left no
reply — 37 on the cases, in 20 conversations, and 16 on the parts — and the
harness passed the empty reply to the customer as the agent's turn. "Halo? Ada
nggak sih yang bisa bantu?" she wrote, and again, and the conversation ran on
to the 180-second wall clock: 8 of Hy3's 108 cases ended there, three of them
its only failures on the refunded livestream order, where it had looked the
order up and never escalated it.

**Why.** The chat backend's comment says that a reply with reasoning and no
answer is surfaced "rather than returning a silent empty turn"; the line under
it sets the content to "", which it already was. To the loop, a reply with no
tool call is the agent speaking to the customer, empty or not.

**What it moved.** Hy3's line on the livestream case, three failures of its
sixteen on the cases; of the others, ten are its own (a refund on top of the
cancellation, on the two orders) and three the profile's phone (#48). No other
agent of the twelve left a reply empty at the step's limit.

**Fix.** Recorded, not changed: every run so far ran this way, and a fix
changes what an agent's step is. The comment now says what the code does. A
model that reasons without a switch is read beside it (RUNBOOK 1s); a rerun of
Hy3 with more room a step, under another name, would measure it without the
cap.

**Lesson.** A comment that says what the code does is a claim like any other.
Test it where it matters: the test here would have been one reply of nothing
but reasoning.

## 56. A retried request got back a different body than the first one did

**What happened.** The service (v75, docs/SERVICE.md) answers a request
carrying an Idempotency-Key once and keeps the answer: a retry with the same
key gets it back instead of running again — one customer message, one refund,
however often a flaky network makes the storefront send it. The test sent one
message twice with one key and compared the two bodies. They differed: the
first had `"error": null`, the retry had no `error` at all.

**Why.** The handler returned a dict, and FastAPI serialized it through the
response model, which writes every field, defaults included; the key kept the
dict itself, from before that. Each was right on its own, and a client that
signs, hashes or diffs a body would have seen two answers to one request.

**Fix.** The answer is rendered once and the key keeps those bytes; a retry
gets them back, and a retried stream gets the turn's last event. The first fix
kept the response model's dump in a JSON column, and the review (#59–#64) found
it still differed on PostgreSQL, whose JSONB reorders keys: the bytes are now
kept as text, and the tests compare bytes, on both databases.

**Lesson.** "The same answer" has to be checked at the boundary that sends it.
What a function returned is not what the client received.

## 57. The load test's slow-model runs measured the provider gate, not the service

**What happened.** With the mock model at 400 ms a call, 32 clients gave 12.2
turns a second and 64 clients 12.0, with the latency doubled. Read as it stood,
that is the service topping out at 12 turns a second — half what the same
server did with no model latency at all.

**Why.** Every model call goes through its provider's gate (resilience.py),
16 calls in flight per process by default. 16 slots at 400 ms is 40 calls a
second; a turn of that workload is three or four calls: 12–13 turns. The extra
clients were waiting at the gate, as it is built to make them, rather than
overrunning a provider. The number was the setting's, not the service's.

**Fix.** `scripts/load_test.py --provider-concurrency` sets the gate and the
result records it; SERVICE.md reads the gate's arithmetic first. With 64 slots
the same run gave 17–18 turns a second (two runs), CPU-bound on its two cores —
and showed the next limit, the tenant's id counter.

**Lesson.** Before a throughput number is the system's, work out what each
limit you configured allows. A bound you set yourself is the easiest one to
measure by accident.

## 58. The service's quickstart sent a form, and got a 422

**What happened.** SERVICE.md's curl examples posted JSON with `-d` and no
`Content-Type`. Run as written against the archive, the first one answered
`422: body: Input should be a valid dictionary` — the server was right: curl's
`-d` sends `application/x-www-form-urlencoded`. Every test passed, because the
tests' client sets the header itself.

**Fix.** The examples send `Content-Type: application/json`; the reply shown
is the one the mock agent gives (its digits are the customer's, so the example
reaches the cancellation).

**Lesson.** Documentation is code that nothing runs. Run it — here, the
quickstart from the extracted archive, as a reader would.

The next six were found by an independent review of the service, by a reader
that had not written it: each finding reproduced with a script before anything
was changed, each fixed with a test of its own in tests/test_service.py (and
#63 in tests/test_harness.py).

## 59. A model's bad arguments took a turn down

**What happened.** `"amount_minor": 1e400` is valid JSON, and Python reads it
as infinity; the platform's money guard took `int()` of it and raised. A
goodwill voucher of 0 broke the vouchers table's CHECK constraint; a credit of
10**19 overflowed its column. Each ended the turn as an HTTP 500 — no fallback
reply, the tool call left unanswered — and on PostgreSQL a tool name longer
than its column was worse: the next turn's crash repair wrote the same name to
answer it, failed the same way, and the conversation could never take another
turn.

**Why.** The turn caught one kind of failure from a tool call, the store's own,
and the benchmark's tools trust their inputs further than a database does: in
the benchmark a voucher of 0 is granted, because nothing stops it.

**Fix.** A tool call that fails in any way is answered as one the platform
could not carry out, and the turn goes on. The money guard reads an amount as
the tools' schema does. A new row's amount must be a positive whole number a
column can hold (`value_guard`), and a write the database refuses anyway is
undone inside a savepoint and recorded as refused, by the rule it broke —
never by the values it carried. Tool names and call ids are stored at any
length. Model arguments that are not numbers JSON has (`inf`, `nan`) are kept
as their names.

**Lesson.** The model is an untrusted client. Every value it sends goes
through what the client of a public API's would, down to the column type.

## 60. An Idempotency-Key was freed after its turn had written

**What happened.** A turn that failed part-way — its lease lost after an
escalation had committed — answered 409, and the key was deleted so that the
client could try again. It did: the retry ran a second turn, the customer's
message was stored twice, and two escalations went to the outbox.

**Why.** "Free the key on failure" is right for a request that failed before it
changed anything, and was applied to one that had.

**Fix.** A key is freed only when its request was turned away before anything
was written (busy, a budget spent, a closed conversation). Once a turn has
begun, its answer is kept under the key whatever it is, an error included, and
a retry gets that answer back. A key whose request died with its process
expires with the turn's lease instead of in 24 hours.

**Lesson.** Exactly-once is decided at the first write, not at the response.
Ask of every error path whether anything committed before it.

## 61. PostgreSQL gave a customer's rows back in another order

**What happened.** After an address change on one of her orders,
`list_user_orders` gave `[O1003, O1009, O1002]` where the benchmark gives
`[O1002, O1003, O1009]`, and replay — which rebuilds on SQLite — called the
correct, recorded call one that "answered differently".

**Why.** The benchmark's tables are dicts, which keep their insertion order;
SQL tables keep none. PostgreSQL writes an updated row to a new place and
returns rows in whatever order it finds them; SQLite happens to return them in
insertion order, so every SQLite test passed.

**Fix.** Every world row carries its place (`pos`): the seed's order, then each
new row in the order its customer's writes committed. Every read orders by it,
on both databases.

**Lesson.** Where a reference implementation iterates, the order is part of the
result. A test on one database cannot see what another does with the order no
query asked for.

## 62. A new turn read the conversation before it held the lease

**What happened.** On PostgreSQL, a turn read its conversation and then took
the lease. A turn finishing between the two statements left the new one with
the conversation as it had been — its tool calls, who it had verified, its turn
number — and the new turn crashed on a duplicate key. The lease's UPDATE also
did not check that the conversation was still open.

**Fix.** The lease first: one `UPDATE ... WHERE (lease free or expired) AND
status = 'open' RETURNING *`, which waits for a turn that is finishing and gives
back the row it left; every check runs on that row. And every write a turn makes
renews and checks the lease, so a turn that outlived it writes nothing more.

**Lesson.** Read what a lock protects after taking the lock. SQLite hid this
too: its write transaction holds the whole database from the first statement.

## 63. An API key would have followed a redirect to another host

**What happened.** The harness reaches every provider with urllib. Asked to
POST somewhere that answers 307 with another host, urllib follows — as a GET,
with the request's headers, the key's `Authorization` among them. Shown with
two local servers; it reaches a real key only if a provider or a gateway
redirects, which none here does.

**Why.** Every key goes only to its provider's endpoint (#47) — at the first
hop. What urllib does at the second was never asked.

**Fix.** Requests that carry a key go through an opener that refuses redirects:
a 30x is the HTTP error it would be, and nothing is sent on. The benchmark's
model calls and `scripts/add_model.py`'s model listing both;
`tests/test_harness.py` redirects one.

**Lesson.** "This key goes only to this host" is a property of the whole client,
redirects included.

## 64. Three smaller things the money and the logs let through

**What happened.** (1) A provider that sent no usage was charged nothing: the
estimate ran only for backends that never report usage, and every real one
says it does. (2) The money guard counts credit against an order only in the
order's currency — minor units of two currencies do not add — so credit for an
IDR order granted in SGD passed it, four times over. (3) A database error's
message can quote the row it refused (PostgreSQL's "Failing row contains ..."),
and it went to the logs with the exception, a customer's words with it.

**Fix.** (1) No usage reported is estimated, marked so, and charged. (2) Credit
naming an order is given in the order's currency, or refused. (3) The log
formatter writes an exception's type, SQLSTATE and frames, never its message;
the engines keep bound values out of their errors; uvicorn's own loggers go
through the same formatter.

**Lesson.** A guard's "never" needs its precondition next to it. "What goes
back never passes what was paid" was true only in one currency.

## 65. A NUL character took a turn down on PostgreSQL

**What happened.** JSON can carry a NUL character (`"\u0000"`), and PostgreSQL's
text cannot hold one. A customer's message with one, a model's reply or tool
arguments with one, a conversation id or a user id with one: each ended in a
500 on PostgreSQL. A NUL in the model's reply failed the step's transaction,
and took the step's ledger row with it — a model call made and not charged.
Every SQLite test passed: SQLite stores NUL.

**Fix.** From the customer, a NUL is invalid input: request fields refuse it
and every id in a path or a query must have its shape (422). From the model, it
is stored as U+FFFD, with its numbers that are not numbers, before anything
reads it (`store.storable`), so the call and its replay see the same arguments.

**Lesson.** A second database is a second set of rules about what a string is.
Test the inputs a client can send against each database the service runs on.

## 66. Three fixes that made new failures

**What happened.** A second review read the fixes of #59–#64 as new code, and
three were.

- **#60's key expiry.** A running request's key was made to expire with the
  turn's lease, so a crash would not wedge it for a day — but the lease was
  renewed by every write and the key by nothing. A turn longer than the lease
  outlived its key; a retry took the key, was told a turn was running, freed
  the key, and the next retry ran the turn again: two escalations. And one
  step could outlast the lease itself — a 30-second wait at the provider's
  gate, then three tries at a slow provider — so another turn could take the
  conversation over mid-call.
- **#64's currency rule.** "Credit against an order in the order's currency"
  contradicts P5.3: store credit is issued in the customer's account currency.
  For a Malaysian customer's IDR order it refused the credit the policy
  requires, and granted the one it forbids — IDR minor units added to her MYR
  balance, IDR 270,000 becoming MYR 2,700.00.
- **The stream's early start (#59–#64 round).** The streamed turn's thread
  read the event loop the app keeps at startup; on a server that ran no startup
  it raised after the turn had taken its slot and lease, and both stayed held.

**Fix.** A heartbeat renews a running turn's lease — and its key — every third
of the lease, from its own thread, so the lease outlives any one step; the
lease drops to 60 seconds, so a dead process frees its conversation within a
minute; an answer is kept under its key even if the key's row was taken in the
meantime. Store credit is in the account's currency, and what has gone back
for an order is counted across currencies, exactly, in SGD at the platform's
rates. The stream asks the loop for itself when it was not kept, and gives the
turn back if anything fails before its thread starts. Each has a test that
fails without it (`test_long_turns` with the heartbeat switched off: two
escalations, three stored messages).

**Lesson.** A fix is new code with the original's blind spots. Review it as
code, against the same spec — here the policy the benchmark already had.

## 67. The service told the agent the wrong market

**What happened.** The system prompt's second line tells the agent where it
is: "user_id **U001** in the ID market". The service filled in the
customer's country from her profile; the benchmark fills in the task's market.
They differ once in 313 tasks: T09, a Malaysian customer whose mouldy dates
came from the Indonesian site, paid in rupiah. Through the service, a real
model would have been told she was in the Malaysian market. The parity test
sent every reference solution through the API and found the verdicts, the
worlds and the action logs equal, all 313 — and a scripted agent never reads
its prompt. The first run of the real-model kit (`scripts/service_sweep.py`,
RUNBOOK 1z), which compares each conversation's prompt digest with the
benchmark's, found it: 214 of 215.

**Fix.** The market is the storefront's to say: `POST /v1/conversations`
takes `market`, one of the six markets the worlds know, by default the
customer's country, and the kit passes the task's. The parity test now
compares the prompt itself, byte for byte, on all 313 tasks; `test_market`
covers the default, a market given, and one that does not exist. Found on the
way: a model served from `http://127.0.0.1` was refused as having no key —
the check knew only the word "localhost"; it now asks what the sweep asks.

**Lesson.** A parity test covers what its stand-in reads. The scripted agent
reads the tool results, so that is what parity covered; a real model reads the
whole conversation, the prompt first.

## 68. The profiler put the database driver's wait at 93% of the CPU

**What happened.** v80 set out to find where a turn's CPU goes, with a
sampler of its own (`pasarbench/service/profiling.py`): every 5 ms, every
thread's stack and the CPU it used since the last look, charged to the stack
it was found in. Its first profile of the server under load put 92.7% of the
CPU in psycopg's `Connection.wait` — waiting for PostgreSQL, which takes no CPU
at all. Python runs one thread at a time, and the sampler needs its turn too:
it gets one when a thread lets go, and a thread lets go to wait. So nearly
every look found the thread that had just been running at the call that
waits, and the CPU it had spent building and sending the statement was
charged to the wait. A second version, made cheaper, skipped a thread that
had not moved since the last look — the same frame at the same instruction —
and the test written for it showed a thread that spun 0.4 s in one call
charged nothing: a spinning loop is paused at the same instruction every
time, so it never looked as if it had moved.

**Fix.** A thread's CPU is charged to the frames its stack held at both
looks — the same frame objects, not frames of the same functions: calls that
ran throughout, which did spend it. What a function is charged was spent in it
or in what it called, never elsewhere; how deep that resolves depends on how
far a thread gets between looks, and the summary says how much stayed with the
service's own frames. A thread's clock is read at every look. `test_profiler`
checks it against threads whose CPU is known: a long call charged 0.392 s of
its 0.400, short bursts between waits 0.165 of 0.166, a waiting thread
nothing. The detail inside a call that a sampler cannot resolve came from
cProfile with a CPU clock on the same turns run one at a time in-process,
where its call counts are exact (≈60 statements a turn, 151,188 SQLAlchemy
coercions for 200 turns).

**Lesson.** A profiler is a measurement like any other, and in an interpreter
with one lock its errors are not random: they land where threads wait, which
is where an engineer is already inclined to blame the database. Test it on a
workload whose answer is known before reading it on one whose answer is not.

## 69. A load test made a regression out of its own arrivals, and hid its own errors

**What happened.** v81 made a turn a coroutine, so that a turn waiting on its
model holds no thread. The load test that was to show it started 1,000
clients at once against a mock model that answered in exactly ten seconds,
and v81's turns came back with a p95 of 58 s against v80's 48 — on the same
throughput, with 110 threads where v80 had 2,005. Three explanations were
tested and failed: that running turns' transactions queued behind new
requests for the shared worker threads (a pool of their own for running
turns, built for it, left the p95 where it was, 58.5 s and 58.7); that the
event loop lagged (its p99 was 0.5 s, against 17 s to explain); and that 64
threads contended for the interpreter's lock with the loop (16 made it worse,
70 s). What it was: the turns came back in waves, every wave queued for the
threads in the order it arrived, and a latency that never varied handed the
next wave back in the same order — the same turns last in every wave, their
waits adding up. v80's thousand threads, scheduled by the operating system,
shuffled the order every time. With the clients arriving over 20 seconds and
each call taking 7 to 13, as a real model's do, v81's tail was the shorter
(p95 46 s against 49, p99 52 against 57).

The same runs found the load test losing requests. At the staggered thousand,
5 to 11 of 3,000 turns ended in "server disconnected without sending a
response" — on both versions — and the load test counted none of them: a
worker thread that raised died, its turn in no tally, and the run exited 0.
uvicorn closes a connection idle for 5 seconds; a client thread starved of
its own CPU (the load generator spent more CPU a turn than the server) sent
its next request just as the server closed the connection.

**Fix.** The load test can ramp its clients in (`--ramp-s`) and stray the
mock's latency (`--mock-jitter`), and v81 is measured both ways
(docs/SERVICE.md); it reports the server's own time of each turn beside the
client's, the event loop's lag (`pasar_event_loop_lag_seconds`, a metric of
the service's now), and counts a request that fails in transport as a failure,
which fails the run. The server keeps an idle connection 75 seconds
(`PASAR_KEEP_ALIVE_SECONDS`), longer than a load balancer's usual 60, so that
the proxy in front of it closes first, as a proxy expects; run again, v81
lost none of its 3,000 requests where v80, still at 5 seconds, lost 16, now
counted. `scripts/smoke_api.py` leaves a connection idle six seconds and sends
on it. The pool kept for
running turns stayed — a test holds every other thread for three seconds,
and a running turn still finishes in 0.6 — and so did a fix the review of it
found: a turn cancelled while it waited for one of those threads kept its
admission slot for good.

**Lesson.** A load test's arrival pattern is part of the result. A thundering
herd with a fixed latency is the worst case for any first-come queue, and
says nothing of the traffic a service gets; a load test that drops what it
cannot count reports a run better than it was. Measure with arrivals and
latencies that vary, and count every request the client sent.

---

## 70. A test of shared limits passed on the path it was not testing

**What happened.** v82 shares a deployment's limits through its database
(`limits.py`). On PostgreSQL a process is to hear at once that another has
joined, left or opened a provider's breaker: a NOTIFY, received on a
connection of its own that LISTENs, taken out of the pool. The test that a
breaker opening in one process opens in the other passed on PostgreSQL the
first time it ran, and the listener had never listened. SQLAlchemy hands out
a pooled connection's driver connection only while the connection belongs to
the pool; the code detached it first and asked for it after, got None, failed
on its first use, logged that, and fell back to the heartbeats — which in the
test came every 0.2 seconds, so the opening still arrived well within the
test's three. The warning was in the test's output, three times, between
lines that said ok.

Making the test's heartbeats 30 seconds apart on PostgreSQL, so that only a
notification could arrive in time, failed it at once; asking for the driver
connection before detaching it fixed it. The same 30 seconds then found a
fault in the design: each process counted the rows written within three of
*its own* heartbeats, so a process whose heartbeat was longer counted a dead
process for longer — 90 seconds here, against the dead one's 0.6 — and
processes that counted differently took shares that did not add up to the
limit.

**Fix.** The listener takes its connection before detaching it. Each process
writes until when it is to be counted — three of its own heartbeats on — and
every process counts the rows not yet past theirs, so all count alike. On
PostgreSQL the test runs its two processes 30 seconds apart in heartbeats and
checks that each counts the other as it joins, that the one left takes the
whole limit as the other leaves, and that each says it hears at once
(`GET /v1/admin/nodes`, `hears_at_once`); its breaker check is held to 1.5 s.
Measured with two real servers, a breaker opening in one was held open in the
other 11–16 ms after (docs/SERVICE.md, v82).

**Lesson.** A fast path with a slow fallback passes a test on the fallback
unless the test's deadline is one only the fast path can meet. When a path
exists for speed, give the test a fallback too slow to pass.

---

## 71. Shared limits that did not keep their word when the database did not

**What happened.** An independent review of v82, before release, read the
shared limits against what docs/SERVICE.md said of them and reproduced seven
defects, each with a script, and two more it could only suspect.

- **A database not migrated to 0003 had no rate limit at all.** The docs said
  a v82 process on such a database keeps each limit its own, as v81 did; the
  shared bucket, failing to find its table, admitted every request instead —
  10 of 10 at 1 a second with bursts of 2, where v81's bucket admitted 2. The
  same on any failed statement: a database that blinked, a pool that ran dry.
- **A process told to stop never stopped if the database did not answer.**
  Leaving deleted its row from the server's shutdown with nothing to bound it;
  behind a proxy gone silent, a server in `deployment` was still running 60 s
  after SIGTERM, stuck in that DELETE, where in `process` it went in 0.2 s.
- **On SQLite every request waited for the write lock.** A shared bucket on
  SQLite is a write transaction a request — BEGIN IMMEDIATE, the database's
  one writer — so reads queued behind any long write: while an operator made
  a tenant of 4,000 synthetic customers (5–7 s in one transaction), a client
  got 91 answers in place of 562, the slowest 3.2 s in place of 0.7. SQLite
  is the image's default.
- **A heartbeat in flight could write a leaving process back.** `stop`
  deleted the row while the heartbeat thread was already past its last check,
  inside its upsert; the process that left was counted 15 s more (21 of 300
  leaves on PostgreSQL when another process's word came 0–3 ms before).
- **A bucket outlived the settings it was made under.** At 0.1 a second a
  tenant's spent burst set its bucket 400 s ahead; restarted at 10 a second,
  it was refused for 396 s, and after a rate of 0, for 95 years.
- **The listener's dropped session logged a traceback of SQLAlchemy's**,
  outside the service's JSON lines, at every PostgreSQL restart; and a
  malformed `PASAR_WORKERS` broke every CLI command, not just `serve`.

Not reproduced, fixed anyway: a process's name held 24 random bits, and
replicas share a hostname's first characters and, in containers, a PID; the
refusal cache was a dict two threads could change at once.

**Fix.** A bucket that cannot be read is the process's own for 5 s at a time
(resilience.TenantLimits, v81's), then asked again. Leaving waits for the
heartbeat in flight, writes nothing after, and gives up after 5 s, leaving the
row to expire. `PASAR_LIMITS=auto` is the default: shared on PostgreSQL, a
process's own on SQLite, where `deployment` is for several processes on one
machine's file and costs that write lock. The listener has a connection of
its own, psycopg's, not the pool's; `PASAR_WORKERS` is read by `serve` alone,
and a bad one is one line. Names carry 48 random bits; the refusal cache, a
lock.

**The second pass.** The review read the fixes as new code, and one was. The
stale bucket was first fixed by pulling a bucket back to the furthest ahead
the reading process's own settings could put it — and two processes with
different settings, as in any rolling change of `PASAR_RATE`, then pulled
each other's admissions back at every refusal: from 10 to 1 a second, 493
and 555 requests admitted in ten seconds (PostgreSQL, SQLite) where 140 were
the most either setting allowed; from a burst of 40 to 10, 2,785 and 2,796.
The bucket is now kept in requests, not seconds — how many it holds and when that was
written, drained at the writer's rate — so that every process agrees on what
it holds whatever its settings: the same three changes admit 139, under the
looser setting's 140, and a bucket filled at 0.1 a second drains at 10 at
once, with nothing to bring back. The same pass found the new claim that a
database "not answering" falls back to the process's own bucket untrue — a
silent database holds a request without an error, as it holds every other
statement (now on the roadmap) — and that `auto` gave each of `serve
--workers 2`'s processes on SQLite its own limits, which it now shares. The
image's smoke test runs its API checks on the image as it is, and its count
of processes on a second start with the limits shared. Each has a check in
`test_shared_limits` (a database not migrated, a bucket spent at a slower
rate, two rates on one bucket, a stop held on a heartbeat that never ends, a
terminated listener, `auto` on both databases and for `--workers 2`, a
malformed `PASAR_WORKERS`).

**The third pass.** The bucket in requests had one fault of its own, on
PostgreSQL under contention: in autocommit `now()` is a statement's start,
and a statement that waited on the bucket's row lock behind one that started
later wrote an earlier time than the one it replaced, so the next drained
that interval a second time. At 3,000 requests a second over 32 clients the
deployment admitted 1.41 times its limit (a trigger counted 3,233–4,144 times
going back in a run); at the default 10 a second, nothing measurable. The
bucket's time no longer moves back (`GREATEST(at, now)`): 0.98–0.99 of the
limit, and the test of it, at 3,000 a second over 24 clients, admits
1.06–1.29 times the limit with the old statement. A refusal now counts a time
written ahead of the database's clock — a clock stepped back — where it
had said 0.1 s for 30 and asked again ten times a second. And the claim that
a rolling change admits no more than the looser setting allows was true for
one setting changed at a time; a rate raised while a burst is cut admits up
to both at once, now said so. The same pass noticed that migration 0003 had
been changed in place between builds; none of those builds left this
machine, and a database migrated with one would be at head with a table of
the wrong shape — the rule every migration tool states, kept now: once a
revision has run anywhere, a change is a new revision.

**Lesson.** A limit shared through a database is only as good as what it does
when the database is not there — not migrated, not answering, or slow behind a
writer — and when the processes sharing it disagree, or crowd it. Each of
these had a sentence in the docs; none had a test that took the database away,
gave two processes two settings, or sent more requests than the limit at
once from many.

---

## 72. Bounded waits that did not add up to a bounded request

**What happened.** v83 set out to bound every wait on PostgreSQL by one
setting, and the first version did bound every wait — each on its own. A
measurement against a database stopped mid-load (SIGSTOP, so that its kernel
still acknowledges what it is sent) found what that did not cover, in turn:

- **The error the bounds raised was not answered.** An `OperationalError` from
  a handler went to Starlette's catch-all, which logs a traceback and re-raises
  it into uvicorn: a traceback a request, and a client that saw its connection
  reset rather than a 503.
- **A failed turn asked the silent database again.** A turn whose transaction
  timed out then waited on its heartbeat's renewal, stuck in a thread, before
  it could answer (15.5 s for a 10 s timeout); a failed tool call wrote its
  failure record in another transaction, which waited out the timeout a second
  time (15.3 s); and the release of its lease would have been a third.
- **A conflict would have been an outage.** psycopg calls a serialization
  failure and a deadlock operational errors, as it does a lost connection; so
  does SQLite a missing table. Classed by type alone, a retried conflict
  answers 503 and a database without its schema says to come back in 5 s.
- **Bounded waits, unbounded requests.** With new customers arriving four a
  second whatever the others were answered, requests during a 30 s stall
  waited up to 27.4 s and 50 were still waiting when the database came back:
  a request waited out the pool's timeout, then a connection's, then the
  watchdog's — each 10 s or less — and every request after it did the same,
  until the threads ran out (78). Bounding each wait bounds no request while
  the database stays silent.
- **The readiness probe's 2 s was the connect timeout's 5**, when the probe
  had to make a connection.
- **The breaker that fixed it opened too soon.** Once a connection had been
  shut down, v83 refused every checkout at once but for one trial a second —
  and the readiness probe's own 2 s deadline counted, so a 5 s stall, shorter
  than the timeout, had 12 of 20 new customers refused that would have been
  answered by waiting.
- **A lease owed was a conversation refused.** A turn cut off gives its lease
  back once the database answers, from a thread that tries every 2 s; until
  then the conversation's next turn — the customer trying again — was told
  409, 16 times in a run.

**Fix.** Explicit handlers answer the database's errors 503
`database-unavailable`, logged once a minute; a turn the database failed asks
it nothing more (the heartbeat abandoned, the tool's failure not recorded, the
lease given back later). `unavailable()` excludes SQLSTATE class 40 and reads
SQLite's own error names. `/readyz` is bounded by a timer of its own, not by
what it waits on. A database is taken to be silent only when a connection lent
for the whole timeout had to be shut down, or a connection could not be made
(`Silence`); then a checkout is refused before it waits, but for one at a
time, a second apart, and the first answer ends it. A turn takes over a lease
its process owes, in the transaction that takes its own. Measured again,
after the review below, stopped for 30 s: the requests it caught answered
503 within 10.9 s, the median new customer in 0.06 s, none still waiting when
the database came back, 49 threads, every client served again within 1.5 s;
stopped for 5 s, shorter than the timeout, every request waited it out and
was answered 200.

**The review.** An independent review of v83 before release, with a cluster
of its own and a TCP relay it could freeze, refuse or silence just after a
COMMIT, reproduced eight more:

- **A restart held the silence for a pool's worth of seconds.** A restart
  leaves the pool's sessions dead; each trial found one, and the pool's
  replacing it within the same checkout was refused as a checkout of its own
  — one dead connection burnt a second: the first answer 8–9 s after the
  database was back, 185 requests answered 503 meanwhile, where v82 answered
  in 1.2 s.
- **A trial whose new connection failed was never over.** The trial's end was
  heard where the pool waited for a connection, not where it made one again,
  so every other request was refused for the trial's whole 30 s: answered
  28 s after the database was back.
- **A retry under its Idempotency-Key was told 409 for a minute** after the
  503 that told it to come back in 5 s: the key was left to expire, though the
  turn had written nothing.
- **A lease whose COMMIT was heard and not answered was held to its expiry**,
  the conversation answered 409 for a minute.
- **A healthy database that refused one connection too many made the
  service silent**: a FATAL is an answer, and was taken for none — 173
  spells of silence and 346 lines of log in 8 s at a role's connection limit.
- **`/readyz` said 503 for a busy pool**: a probe waiting its turn for a
  connection was taken for a database that did not answer, on a healthy one.
- **A deadline longer than the timeout was kept longer**: `PASAR_DB_TIMEOUT=1`
  and a readiness probe's 2 s gave a connection 2 s.
- **The healthy path was 6–8.5% slower at 8 threads**, a checkout and a
  `SELECT 1` at a time: every lend took a lock and woke the watchdog, and
  asked the kernel for the socket's identity.

Fixed: a checkout is admitted once, whole — its wait, a connection made, a dead
one replaced — and a trial's that fails, wherever, is over; a key whose request
the database did not answer is forgotten once it answers (and an answer it did
not take is sent all the same, and kept once it does); a lease's transaction
that it did not answer is given back in case; a connection refused with a FATAL
is an answer; `/readyz` asks on a connection of its own, and through the pool
only while the database is taken to be silent; a deadline is the timeout at
most; the watchdog is told of a connection with a dictionary write and no lock
— it looks four times a second — the socket's identity noted when the
connection is made: 1,478 transactions a second at 8 threads against v82's
1,527 and the reviewed build's 1,429 (medians of 15 runs each, alternated;
what is left is the server arming its statement timer for each statement).
After a restart (3 s down, 16 clients) the clients are answered again 1.0–1.1 s
after the database is back at the median, as with v82, where the reviewed
build took 7.1 s — a trial refused at once is tried again sooner than one that
waited — and the restart's requests are answered 503, where v82 answered them
500 and logged 238–252 tracebacks. Two the review suspected are fixed too:
the watchdog checks the socket on a duplicate of its descriptor before it
shuts it, so a number reused between the two is never the one shut down; and
a statement's own limits (SQLSTATE classes 54, 55) are no longer outages —
only a connection's, the server's resources', an operator's and the system's
(classes 08, 53, 57, 58). Each has a test.

**Lesson.** A timeout bounds a wait; only refusing to wait bounds an outage.
The first measurement had no traffic arriving during the stall, so each client
waited once and the bounds looked like the answer; with arrivals they were the
start of one. And a breaker is two machines, one that opens and one that
closes: the first was measured against a database that stopped, the second
only against one that came back as it went — not one that came back from a
restart with every pooled session dead, refused a connection with an answer,
or was merely busy.

---

## 73. A parameter named after a column

**What happened.** v84 writes a model call's step as one statement on
PostgreSQL: data-modifying CTEs — the ledger row, the conversation's UPDATE,
the message, the event — executed by SQLAlchemy. The first version named the
ledger's parameters after the ledger's columns, as every INSERT in the
service had (`tenant_id`, `model`, `prompt_tokens`, ...), and it failed:
"a value is required for bind parameter" — a parameter of the statement's
own nobody had written. SQLAlchemy takes a parameter whose name is a column
of a DML statement for that column's new value, and adds it to the
statement; inside a CTE too. The conversation's UPDATE has columns named
`tenant_id`, `model` and `prompt_tokens`, so the statement had grown a
`SET tenant_id = …, model = …` of its own. It failed only because those
parameters had no values; given the ledger's, it would have run, and
written a ledger's model into the conversation's row, every step, with no
error.

**Fix.** Every parameter of a one-statement write is named apart from every
column of the tables it writes (`l_model`, `d_prompt`, `m_seq`, ...), and a
test compiles each statement again with its own parameters as SQLAlchemy's
column keys and fails if anything is added.

**What else the measurement caught.** The relay that puts the database 1 ms
further off (`--db-latency-ms`) was wrong twice before it was right. The
first ran on an event loop, whose timers are whole milliseconds: it added
3.0 ms to a round trip, not 1. The second, two threads a connection, added
1.3 ms with one client and 1.9 ms with sixteen on its own, and under the load
test's sixteen clients the version that made more round trips lost more to
it — v83 a quarter of its turns a second, v84 a ninth — so that v84 came out
29% ahead through it, where in the same session without it it was 10%. It
is one thread now, waiting on every socket at once and holding each packet
to its time to the microsecond: on its own, 1.45–1.53 ms from one client to
sixteen; through the load test, sixteen clients answer as many turns a
second as without it, in either version. Under load it waits for the two
cores with everything else — 1.4 ms at one client, 1.9–3.2 ms at sixteen —
so the round trip it adds is sampled throughout every run and reported with
it, and its CPU apart from the database's.

**The review.** An independent review of v84 before release, on a cluster of
its own and with a relay that passes a statement to the server and loses the
answer, found seven more:

- **A turn's end whose answer was lost ran the turn again.** On PostgreSQL a
  turn's end is one statement in autocommit: its own COMMIT. When the
  database ran it and the answer was lost on the way back, the turn answered
  503 and its key was forgotten, as v83 forgets the key of a request the
  database did not answer — and the retry ran the whole turn again under the
  same key: a second escalation, after a turn the log shows completed. (v83
  has the same case, narrower: its end's COMMIT run, and the answer lost.)
- **A tool call whose lease was taken mid-call was a 500.** A call's record
  that ran into the rows the conversation's new holder had written broke a
  unique key, and the turn answered it as a call the platform could not carry
  out — whose own record ran into the same rows: a traceback, and a 500 kept
  under the key. One statement at a time as well: v83's path too.
- **A statement whose lease was another's ran inserts, and rolled them
  back.** The first one-statement record and start wrote some of their rows
  through the gate and some beside it; with the lease gone those ran and were
  rolled back with the statement's transaction — an event id used up each
  time, and a unique key broken where the new holder had written the same
  rows.
- **A step's time was taken before its wait for a connection**, so a step
  that waited for one renewed its lease from before the wait: up to the
  pool's timeout early.
- **The statement count reset the whole cluster's statistics** — every
  database's on the server, not the load test's alone — and on a server that
  does not track utility statements it would have counted no BEGIN and no
  COMMIT, without saying so: of what v84 saves a turn, the 8.2 that are
  BEGINs and COMMITs.
- **The relay's round trip was measured before the run**, on an idle relay,
  and its CPU counted with the database's.
- **`--root`, to measure another tree, measured whichever came first on
  `PYTHONPATH`.**

Fixed: a key whose request the database did not answer is settled once it
answers — kept with the turn's answer if the turn's end is written, its
`turn.completed` holding it, forgotten if not — so the retry gets the turn
back, on both paths; a tool call that fails once the lease is another's ends
the turn 409, as a step that finds the lease gone does; every row a
one-statement write makes but the ledger's goes through the gate, so with no
lease it runs no insert and draws no id; a statement that stands alone takes
its time once it has its connection; the statements are counted as the
difference of two snapshots of the database's own, and a server that does
not track BEGIN and COMMIT is reported as such, not counted; the relay is
sampled during the run and its CPU reported apart; and `--root` comes first
on the server's path. Each has a test, or a line of the load test's output.

**Lesson.** A library's convenience is a rule of its own: here, that a
parameter's name can be a column's value. Code that has always used it
safely — one table a statement — keeps doing so until one statement writes
several. And a statement in autocommit is its own COMMIT: an answer lost on
its way back is a write made and not heard, and a rule that forgets what it
did not hear makes it twice.

---

## 74. A statement that was fast until the statistics were stale

**What happened.** v85 reads a customer's slice in one statement: each of
her tables a JSON array, and the tables of her orders by
`order_id IN (SELECT order_id FROM orders WHERE tenant_id = … AND user_id = …)`.
Tried by hand on the load test's database it took 1–5 ms. In the load test
it took 100 ms on average, and a turn's p99 went from 51 ms to 281 ms at one
client, and from 527 ms to 2.3 s at sixteen, where the database ran out of
CPU: 30.6 turns a second where v84 answered 43.9. The statement was not
waiting. pg_stat_statements counted 134,000 buffers a call, and auto_explain
showed where they went.

The load test seeds its tenant as each run starts, and until autovacuum's
next ANALYZE the planner's statistics hold no row of it: it estimated one row
for the tenant, and planned each table of her orders as a nested loop —
every one of the tenant's 500 order items against every one of its 500
orders — 214,000 buffers and 125 ms for one slice. v84 read the same tables
by the list of her order ids; the statement by hand ran on tenants analyzed
by then.

**The first fixes were not.** `order_id = ANY` of her order ids, as an array
the statement built, took the quadratic out: 544 buffers where the first
shape read 1,108,069, on a tenant of 1,200 order items seeded a moment
before. The review found what was left. The planner cannot see into an array
built in the statement, and made the ids a filter on a scan of the tenant's
rows in each table: 6,165 buffers for a customer with one order on a tenant
of 15,000, where v84's read by her one id took 15. A join from her orders was
planned the same way. Reading each table one order at a time — a LATERAL
subquery, kept from being flattened — was planned as lookups, until one run
of the test in three: with no statistics of the tenant at all, the planner
may as well take a table's primary key, scan its prefix for each of her
orders and filter, as use the (tenant, order) index — 1,229 buffers for
three orders. Whatever the statement's shape, the plan was the statistics'
to choose.

**Fix.** Seeding a tenant ends with ANALYZE of the tables it filled, as any
bulk load should, so that the planner counts the tenant from its first turn;
and each table of her orders is read one order at a time on its (tenant,
order) index. A slice reads 33 buffers for a customer with one order and 66
with three, right after her tenant is seeded; on the review's tenant of
15,000 orders, 21 and 30, where v84's read took 15 and 21. A test seeds a
tenant, checks that its statistics were gathered, and bounds the slice's
buffers by her orders.

**What else the tests caught.** The comparison of one statement a step with
one at a time, kept from v84, found the second tool call of a turn recorded
as run twice: after a write, the next read tried the slice from before it,
which its record refused, and read again. Correct, and a statement wasted, on
every read after a write of the process's own: a write now forgets the slice
it ran on once it commits, and the record says one try.

**The review.** An independent review of v85 before release, on a cluster of
its own, found three more:

- **A turn refused took the lease first.** The lease was one statement, and
  a turn found out of turns, out of budget or out of its tenant's day gave it
  back with a second; between the two, every other request on the
  conversation was told 409, a turn is running — 190, 185 and 214 times in
  240 requests at once from two processes, where v84, whose refusal rolled
  the lease back in its transaction, told every one why.
- **The conversations kept counted a tenth of what they held.** The budget
  counted their text's characters: not the tool calls' arguments nor the
  actions', Thai as one byte a character where Python holds two, an object
  as nothing — with 6,000-character arguments, they held 10.9 times what was
  counted, 10.7 times the budget.
- **The test switch could not fail a test.** A difference it found was
  raised inside a tool call, which the turn answered as a call the platform
  could not carry out, and replied 200; the suite asked only that many
  checks were made, and counted each before it compared. And with the switch
  on, its own check took a second connection from a pool of one: 503.

Fixed: the lease is taken only if a turn may run — the conversation's turns,
budget and tokens, and the tenant's day, in the statement that takes it —
and a request refused reads why: 240 of 240 told so. What a conversation
kept holds is counted as Python counts it, as each turn adds to it: 562 KB
counted for 464 KB held. A difference fails the turn, is noted, and the
suite fails if any was; the check reads on the call's own connection. Each
has a test.

**Lesson.** A statement measured is a statement measured on the statistics
of that moment. The one that read her world was fast on every database it
was tried on by hand — each analyzed by then — and slow only on the data a
run had just written, which is also what a new tenant's first hour looks
like; and three shapes of it later, the plan was still the statistics' to
choose. The counts said it before the timings did: 30.8 statements to 14.5
looked like the whole of it until the database's CPU, counted apart, came
out higher where it should have been lower — 25.5 ms a turn where v84's was
13.7. And a check is only as strong as the path that reports it: one that
raises where errors are caught and answered checks nothing.

---

## 75. A lock the foreign keys waited for

**What happened.** v86 writes a tool call's change and its record as one
statement on PostgreSQL, and its first form locked the customer's row as
every write had since the service began: `SELECT ... FOR UPDATE`. Every test
passed, and the load test with it. The independent review ran the load test
with every worker on one customer and two server processes, and a new
conversation every turn: 40 deadlocks in 9 runs, where v85 had 1 in 6 — 13
conversations opened answered 500, and 22 tool calls answered as ones the
platform could not carry out. Opening a conversation inserts a row whose
foreign key names her customer row, and the check takes `FOR KEY SHARE` on
it; `FOR UPDATE` conflicts with that, and with her row updated by the write
before, the two waited on each other along the row's versions. v85's
transaction took the same lock, held it for a whole transaction, and
deadlocked the same way, rarely; v86 took it on every try of every write.

**Fix.** Her row is locked `FOR NO KEY UPDATE`, in the statement and in the
transaction alike: every writer of hers still waits for it — it conflicts
with itself — and her foreign keys' checks never do. With it, no deadlock in
the same runs. A statement that loses one anyway is a lost try, run again as
a transaction's deadlock always was, and opening a conversation runs again on
one too. A test holds her row as each kind of write does and opens a
conversation of hers, which must not wait.

**What else the tests caught.** The statement takes her own changed fields
as JSONB, and SQLAlchemy writes Python's None into a JSONB parameter as JSON's
`null`, not SQL's NULL: `IS NULL` was false, and every write that did not
change her row advanced its version anyway. The comparison of one statement
a write with one statement at a time — which compared the conversation's rows
but not hers until this version — found it at once, and the reference
solutions failed with it. The parameter binds None as NULL now, and the
comparison covers her row and the outbox.

**What else the measurement caught.** The first count of a v85 turn on the
new machine was 40.4 statements, not 15: `pg_stat_statements.track` was
`all`, which counts what the server runs inside a statement — 18.8 a turn
were the foreign keys' own checks. The counts in SERVICE.md are of what the
service sends, each a round trip: `track = top`. And on macOS the
PostgreSQL suite stopped at a socket option only Linux has, and the load
test could not count the server's CPU, which it read from /proc: both read
what macOS has now.

**The review.** An independent review of v86 before release — five
reviewers, each on a PostgreSQL cluster of its own, each finding run again
by a second — found, besides the deadlock:

- **A deadlock in the statement failed the call.** Only the transaction's
  were run again: the statement's was answered to the model as a call the
  platform could not carry out.
- **A customer under contention wrote worse than in v85.** With every worker
  on one customer, nearly every write lost twice — on the slice kept, then on
  her world read again — before the transaction ran it: 196–198 of 200 writes
  at three tries, the turns a second 344–379 where v85 answered 435–486, and
  533–560 ids drawn for 200 kept. A write that loses on a world it had just
  read now sends her writes to the transaction for a second.
- **The statement's UPDATEs scanned the tenant.** PostgreSQL takes a
  function's rows for 100, and planned the changed rows' list joined to
  `orders`, `order_items` and `payments` as a scan of the tenant — or, as the
  plan it caches, of the table: 518 buffers for a voucher that changes none
  of them, where an update by key reads 3. #74's class, in a
  statement the load test's writes never exercised. Each UPDATE is now off
  when its list is empty, and looks its rows up by their keys; a test
  explains the statement as sent and as cached and fails on a scan.
- **A call that fell back to the transaction drew new ids**, so that after a
  change the store refused, every later id was one higher than one statement
  at a time gives. The ids a try drew and did not keep go to its next try now.
- **A database error under a tool's catalog read was the tool's answer** —
  its SQL shown to the model, replay told the call answered differently. v85
  had it too, on its reads. Every statement a call runs with no transaction
  notes its error now, raised once the tool is done.
- **Nine checks that no test made**: mutants of the statement — its UPDATEs
  ungated, her own row's version unchecked, her lock dropped, the id's error
  swallowed — passed the suite. Each has a check now, and each check fails
  with its defect put back: 20 mutants, 20 caught. A test that crashed ended
  the suite with no summary; each test runs on its own now.
- **A field the statement does not write** — not a column, or the row's key —
  was dropped without a word, where the transaction refuses it. No tool sets
  one; such a change goes to the transaction now.

Left as it is: a new id equal to a row already in her slice overwrites that
row, in the transaction as in v85 — the benchmark's own allocator does the
same, and the service matches it (only task T14 seeds such an id, REF9999).
And one fixed that was older than v86: a test that ended every session of one
name on the cluster, another run's among them, ends its own database's now.

## 76. A stream read as a string splits its lines

**What happened.** v87 reads a provider's answer as it streams, and its
first form read the stream's lines with httpx's `aiter_lines`. That splits
lines as Python's `str.splitlines` does: at CR and LF, and also at U+2028,
U+2029 and U+0085, which JSON may hold raw inside a string and which many
servers write raw (pydantic's, `json.dumps(ensure_ascii=False)`,
`JSON.stringify`). Server-Sent Events end a line at CR, LF or CRLF and
nowhere else. The independent review sent a reply holding one of them: the
data line was cut in two, its JSON did not parse, and the error was not one
the gate retries — the turn ended on the fallback reply, nothing was charged
though the provider had answered, and five such turns opened the provider's
breaker for every turn on it, streamed or not. The same answer sent whole
replied. Every test passed: the test's stand-in provider escaped every
character it wrote, as Python's `json.dumps` does by default, and so did the
load test's.

**Fix.** The stream is read as bytes and split at CR, LF and CRLF alone
(`models._Events`), as the specification reads it: a byte order mark first
dropped, comments skipped, an event with empty data none, a long line joined
once however many pieces it came in. A test reads one stream at every size of
piece from one byte to all of it — CRLF split in two, a character's bytes
split, U+2028 raw — and the stand-in writes raw for the turns that check it.
The service's own frames carry the three characters escaped, so that a client
that splits as `str.splitlines` does — the load test's own `--stream` reader
did — reads them too.

**What else the review found**, each reproduced, each fixed and tested before
release:

- **A stream that ended cleanly mid-answer was the answer.** A proxy that ends
  the response part-way, or a server that closes a response with no length:
  the text so far was stored and charged as the reply, a tool call cut short
  run with what had come. A chat completion is done when its choice says why
  it stopped, a message at `message_stop` or a stop reason; before that, the
  end of the stream is a dropped connection, retried.
- **A 200 that was not a stream was an empty reply**: a gateway that ignores
  `"stream": true` and answers whole, or answers an error with status 200.
  An answer that is not `text/event-stream` is read as a whole one now, and
  an error in it is the provider's error.
- **An emoji sent as two escaped halves in two events** — a server that cuts
  text by UTF-16 units — was two halves in Python: the client's stream died
  writing the first, the step could not be stored (on either database), and
  the call went uncharged. A half that ends a piece waits for the next, and
  `store.storable` puts two halves together and makes a half alone U+FFFD, as
  it makes NUL — which also closes the same hole in a whole answer, v86's too.
- **An error inside a stream was retried less than the same error as a
  status**: OpenAI's rate limit (`rate_limit_exceeded`), a numeric code,
  LiteLLM's and vLLM's shapes were all a 400. The status an error names is
  used now, else its kind; an error object at the top, an error event in
  words and `finish_reason: "error"` are errors too.
- **Shapes put back together wrongly**: tool-call pieces with no index merged
  into one call, a name repeated in every piece doubled, usage in the choice
  (Moonshot's shape) lost, usage fields of null in an Anthropic
  `message_delta` crashing the turn, text in a block's start not said, a
  later `message_delta` clearing why it stopped.
- **The reader waited past `[DONE]`** for a response held open — to the call's
  timeout, which then retried a complete answer. It stops at the answer's end
  now, and reads on a quarter of a second at most for the response's own.
- **An error sent inside a stream closed the connection**, so that under a
  provider's overload every retry opened a new one (a TLS handshake each),
  where the same error as a 529 kept it. The response is read to its end
  before the error is raised.
- **Frames out of their order**: the error frame went ahead of text that was
  waiting for its frame, and the next step's first text waited out the frame
  interval of the step before. A model.error said it was streamed when its
  provider's breaker had kept the call from being made.
- **Twelve gaps in the tests**: 41 mutants that left the whole suite
  passing — Anthropic's errors ignored in its stream, the frames not run
  together, text sent only at the end, a withdrawal ahead of its own text,
  every backend streamed, reasoning said, every piece logged, first_token_ms
  zero, a withdrawal counted in bytes, the mock's first piece late, the load
  test's reader counting a turn without its end. Each has a check now.

**The review of the fixes** — three agents putting each fix's defect back,
two trying to break the fixes, each finding run again by a second — found
more, each fixed and tested before release:

- **`[DONE]` was taken for the answer's end.** A gateway may send it
  whatever happened upstream (one-api does, after a scanner error): a reply
  cut short was kept again. Only a reason to stop ends a chat completion now.
- **A stream whose lines end in CR alone** — which the specification allows
  — had each event read one piece late, and a response held open after its
  last event waited out the call's timeout. A line ended by a CR is read at
  once, and an LF after it taken for its CRLF's.
- **A response that ended inside an event** was the provider's malformed
  JSON, not retried, where ending one byte earlier was a dropped connection,
  retried. It is a cut now, retried.
- **A complete answer whose connection dropped before `[DONE]`** — its reason
  to stop and its usage already read — was retried, and billed twice. It is
  kept.
- **An Anthropic error event whose data names its own type** was ignored; a
  media type in capitals was not a stream; a 200 that is an error was the
  provider's error in a streamed turn and a parse error in a whole one — it
  is the provider's error in both now. The error frame and the replay of a
  streamed turn under its key still carried U+2028 raw.
- **The mock streamed its text 7–11% slower than it answered whole**, its
  sleeps relative and each overshooting; it keeps its schedule from the
  call's start now, as the load test's stand-in does. And the test's
  stand-in provider was left running when a check raised mid-way.
- **26 of 94 mutants survived** the new checks — a byte order mark before
  data, a response's deadline or a dropped connection after its answer, an
  error spelled `RateLimitError`, a cancelled turn's waiting text, the load
  test's worker dying on a frame it could not read, among them. Two were
  equivalent (no check can fail while the code stays as it is), and one
  became so when `[DONE]` stopped ending an answer. One has no check: the
  load test's stand-in sending on its schedule from the start, which no
  timing the reviewer tried told apart from the old one, but for a stand-in
  stopped mid-answer. Each of the others has a check now. The fixes of this
  pass were put back one at a time too: 16 mutants, 16 caught.

**What the review measured.** At 64 streamed turns at once on a provider
that sends a piece every 5 ms, one process cannot read the streams on time:
fewer turns a second than v86 and a slower first text in one run of five
(SERVICE.md, v87, says how much now). Reading a stream costs CPU for every
piece, where a whole answer is one read.

**What else went wrong building it.** The load test's stand-in provider was a
FastAPI app first; with `from __future__ import annotations` in the module,
FastAPI took its handler's `request` for a query parameter and answered 422
to every call — it is a Starlette route now. The first review run was lost
when the machine slept: every reviewer's connection died with nothing
returned, and it was run again. And the reader's rewrite for long lines (one
join a line, not one a piece) first dropped a last line left after a lone CR;
the test that reads the stream at every size of piece caught it before it
was run anywhere else.

## 77. A customer's token read what the storefront's backend reads

**What happened.** v88 gives a customer a token of her own, which her client
sends where the storefront's backend sends the tenant's API key. Its first
form decided what she could reach — her conversations, another customer's a
404, the ledger and the audit log a 403 — and not what those answers held.
Through v87 only the backend read a turn's answer, its events and its
conversation's settings, and they hold the operator's own words. A provider's
failure is recorded as its exception says it — `HTTP 401 from <url>: <the
provider's body>` — the model's `base_url`, which may be a gateway inside the
operator's network, and what the provider said back: a key's first and last
characters, an organization's id. A conversation's model settings say where
its model is served from (`base_url`) and what is sent with each call
(`extra_body`: a pool, an adapter). The independent security review gave a
model a provider that answered 401 and posted a message with a customer's
token: she read the gateway's address, the masked key and the organization in
the turn's answer, in its `model.error` event and in its stream, and the
model file's `base_url` and `extra_body` in her conversation. Every test
passed: they checked which conversations she reached, not what each told her,
and the tests' failing providers said nothing an operator would keep.

**Fix.** What a customer's token is told is filtered where it leaves the API
(`app.to_her`, `event_to_her`, `conversation_to_her`): a failed provider's
words are a fixed sentence — in the answer, the stream, the events, the
answer kept under her Idempotency-Key and the one kept after the database
lost it —, `base_url` and `extra_body` are left out of her conversation's
model settings, and the system prompt is the storefront's (403). The
storefront's key reads all of it, as before. A test's provider fails in an
operator's words, and the test reads each place she could find them.

**What else the reviews found** — one for correctness, one for security —
each reproduced, each fixed and tested before release:

- **The storefront's Idempotency-Keys changed under it.** The first form
  refused a key holding a control character whoever sent it — a tab among
  them, which v87 took. The storefront's keys are v87's again, but for one
  that begins as a customer's is kept (`\x1e`): 400.
- **Her list was a scan of her tenant's conversations.** The page a
  customer's token reads by default — hers, newest first — had only the
  tenant's index (tenant, created_at): on PostgreSQL, with another customer
  holding a million conversations, a parallel scan, 41 ms where the
  storefront's page took 1.8; on a tenant among others, a scan of every
  tenant's rows. Migration 0004 indexes a customer's conversations, built
  CONCURRENTLY, and a test EXPLAINs her page on a tenant among others.
- **`PASAR_TOKEN_MAX_SECONDS` of nan or inf turned the lifetime check off**: a
  token good for ten years was taken. Refused at start now, as 0 and less are.
- **Half a surrogate pair in a signed `sub`** — JSON spells it `\ud800`, and a
  JavaScript storefront can make one — was a 500 and a traceback on every
  request: a claim refused now.
- **A database not migrated to 0004** answered the operator's new token key
  with a 500, and every token cost a statement that failed (an ERROR in
  PostgreSQL's log each time): 409 saying to migrate, and asked once in 30 s.
- **0004 could not be run again once cut off** between its table, committed,
  and its index, built outside the transaction: the table is made only if it
  is missing now, and an invalid index a failed build left is dropped first.
  Its docstring had said so before it was so.
- **A customer could not repeat her own market** (a body naming the country
  her token opened in: 403); **`?after=` past 2⁶³−1 was a 500** (v87's too,
  now any customer's to send); the API's document listed 403 on every route;
  the CLI printed tracebacks for a bad `--seconds` or a short secret; and no
  log line said whose key or token a request came with.

**The mutation review** made 177 mutants of the new code and its fixes; 43
passed every check, 42 of them distinct — among them the revoke route without
its operator check, a signature compared only as far as it went (one byte of
it: forged once in 256), her token not held to the tenant's rate, the key
cache's ttl ignored, `PASAR_TOKEN_MAX_SECONDS` read from nowhere, a streamed
answer kept under her key unfiltered, and a database that does not answer
taken for a refused token (401: sign another, where 503 says wait). 35 have a
check now. Seven have none: six that no check can tell from the code as it is
(a nesting the length limit refuses first, a route with no caller), and one
— an unmigrated database's warning every 30 s rather than every minute — that
only a test with its own clock could. Writing the check
for one found a defect: `customer-token --key pst_...` was taken — argparse
reads `--key` as short for `--key-id` — and signed the key into the token's
header, where the CLI takes the key from the environment so that no shell's
history keeps it. That command takes no abbreviation now, and a key id that
is not one is refused.

**What else went wrong building it.** The first design kept only the public
half of each key (Ed25519); installing `cryptography` was refused by the
session's permission check, and the design became HS256 with each key
derived from a deployment secret and its row, so that a copy of the database
still signs nothing. A test meant to spell a part two ways flipped a
character that sometimes decoded to other bytes; a test database's name was
another test's. And measuring v87 beside v88 on one database failed at the
first v87 run after a v88 one — v87's migrations do not know 0004 — so each
run starts on an empty database.

## 78. An erasure that left what it erased

**What happened.** v89 erases what a customer said: a conversation's messages
and events, its tool calls' and actions' arguments and errors, and the
answers kept under its messages' Idempotency-Keys — which v89 tags with the
conversation, so that the erasure finds them. Its first form found only those
it had tagged. An answer kept before migration 0005 — the last day's, at the
upgrade — or by a v88 process still serving during a rolling upgrade names no
conversation: both independent reviews, one for privacy and one for
correctness, erased a conversation and retried a message under its key, and
were answered 200, `Idempotent-Replayed: true`, with the erased reply. The
row outlived its expiry and every sweep; only the operator's `gc` removed it.
Every test passed: their keys were all kept by v89. Two more places kept a
customer's words: a call to a tool that does not exist is recorded under the
name the model gave it, which can be anything the model wrote — "refund jane
at 12 Jalan …" in the review — and the audit endpoint showed it after the
erasure; and on SQLite a deleted row stays in the database file unless the
build overwrites deleted content (this Mac's does; one without the option
kept her words in the file).

**Fix.** Migration 0005 tags the answers kept before it: a turn's answer, as
the API sends it, begins `{"conversation_id":"cv_…","turn":`, and is tagged
with that id; an opening's and an error's hold nothing she said and are left.
A tool's name the model made up is erased with the call (`unknown`, as the
metrics have it), and so is the call's id. SQLite overwrites what it deletes
on every connection (`PRAGMA secure_delete`). What stays is documented: the
answers a v88 process keeps during a rolling upgrade, until they expire and
`gc` forgets them; PostgreSQL's dead rows until a vacuum, its WAL, replicas
and backups; SQLite's write-ahead log until its pages are written over.

**What else the reviews found**, each reproduced, fixed and tested before
release:

- **On SQLite, a reader picking up with `?after=` was never told.** An
  event's id there is the table's rowid, and a freed one is given again: the
  erasure deleted the conversation's events and then wrote
  `conversation.erased`, which, when that conversation's events were the
  newest in the table, took an id below the reader's. The event is written
  first now, and the others deleted after it.
- **A customer with more than 65,535 conversations could never be erased** on
  PostgreSQL — a statement takes that many parameters, and the error psycopg
  raises has no SQLSTATE, so the API answered 503, the database "not
  answering", every time. Her conversations are erased a thousand ids a
  statement, still in one transaction: 66,000 of a message each in 2.0 s.
- **A sweep and a customer's erasure deadlocked** (each locks conversations in
  its own order) in 7 of 60 rounds, and the sweep was not run again: every
  tenant after that one waited for the next sweep, and the batches it had
  erased went uncounted. A batch is run again on a deadlock now, and counted
  as it commits.
- **Closing a conversation as it was erased** wrote `conversation.closed`
  after `conversation.erased`, and moved `closed_at`; a close writes only a
  conversation still open now.
- **The erasing process could keep the conversation after all**: an erasure
  that landed between a turn's end and the turn putting its history in the
  process's cache was followed by the put. The cache keeps out the last 4,096
  conversations erased on its process.
- **`PASAR_RETENTION_SWEEP_SECONDS=1e-6` was taken**: 7,241 sweeps a second,
  each a write transaction on SQLite. Less than a second is refused.
- **Two things said were not so**: that retention counts from a
  conversation's last turn (closing it starts the count again: from its last
  turn or its closing, now said), and that the sweep forgets expired
  Idempotency-Keys (`gc` does; now said).

**The reviews' second pass**, over the fixes, found one the first fix had
made: the tagging ran in the transaction that added the columns, so their
tables' locks were held while it read every answer kept. With 150,000 kept
answers, 24 of 31 reads of conversations during the upgrade waited past a
200 ms lock timeout; with 1,000,000, the correctness review's reads waited up
to 9.8 s — past the 8 s a v88 process still serving gives a statement. The
tagging is a statement of its own now, after the columns are committed: 0 of
66 and 0 of 76 reads waited. It also found a tool dispatched under a name a
later version retires turned `unknown` (kept now: a call that reached a tool
keeps its name); a customer of 60,000 conversations and 1.2 million messages
past what one request's transaction is given (`PASAR_DB_TIMEOUT`): the API
answered 503 after 10 s, erased nothing, and the process refused others'
requests for a second, as it does when the database does not answer — the
CLI's `erase-customer` now takes as long as it takes, and the API's bound is
documented; SQLite's write-ahead log keeping her words after the database
file had none (documented, with the checkpoint that empties it); and three
sentences that said less or more than is so. Its mutation pass made 34
mutants of the fixes: 30 failed a check, three make no difference a check
could see, and one — a chunk writing one `conversation.erased` fewer than it
erased — has a check now.

**The mutation review** made 103 mutants of the new code; 38 passed every
check. 26 have a check now — among them a sweep's keyset written as an OR alone, which looked
before where the last batch ended and, with a conversation a turn held, never
ended; a sweep's look without `created_at < cutoff`, which read every one of a
tenant's conversations when none was past its period (453 buffers where it
reads 2); a failed call's error left; the first sweep an hour after starting;
the customer's route and the sweeper not forgetting the history cache; a
read-only erased conversation leaving its customer out of replay; `gc` not
sweeping; and 0005's indexes built without CONCURRENTLY. One has none: an
answer settled after the database lost it, kept without its conversation —
it differs only if an erasure commits between two statements of the
settling, which a test would have to hold open. The rest make no difference
a check could see; one of them, the batch's LIMIT a bound parameter, is how
the code is written now.

**What else went wrong building it.** The plan test found the sweep's look
read every one of a tenant's conversations not yet erased under a cached
plan: written as `created_at > a OR (created_at = a AND id > b)`, PostgreSQL
planned the OR as two bitmap scans and a sort of all they found. As a range
of the index and a filter (`created_at >= a AND (created_at > a OR id > b)`)
it reads the index in order and stops at the batch. A LIMIT written into the
statement was added at the same time, on the belief that a cached plan's
unknown LIMIT was the cause; the mutation review showed it plans the same as
a parameter, and it is a parameter again. And the plan test's first data —
every conversation one customer's — made the customer statements' plans look
wrong where a storefront's many customers make them right: its tenants have
2,000 customers each now.

## 79. Each customer held to her own limit, and five of them to the storefront's

**What happened.** v90 gives a customer, on her own token, a rate of her own
(2 requests a second, 20 at once) taken before her storefront's (10 and 40),
so that one customer could no longer spend the requests of the rest. It did
that: one customer flooding as fast as she could got exactly her burst and
her rate, and nobody else was refused. The abuse review then flooded from
five accounts at once — a storefront that lets anyone sign up gives anyone
five — and 10 / 2 = 5 customers at their own limit are the storefront's
whole rate: over 15 s the storefront's own backend, reading 4 times a
second on its API key, had 29 of its 60 requests refused, and another
customer 12 of her 15. Every test passed: each test had one customer
flooding. The 429 a token was given said the storefront's rate besides
(`"more than 10 requests a second"`, `"scope": "tenant"`), which is what
working out the five takes.

**Fix.** The tenant's bucket keeps a quarter of its burst for its key: a
token is admitted by it only while that much more would still go in, and
the key may take all of it. Under a flood the bucket stands a quarter below
full, so the key's requests, sent below the tenant's rate, are never
refused for the customers' — they take what the key leaves. A token the
tenant refuses is told so without the storefront's rate, and that refusal
is remembered apart from the key's, which it would otherwise have refused
too. Rerun after the fix, five accounts and ten: the key 60 of 60 in both
modes. The other customer is still refused with the five (0–3 of 15
answered): any limit a customer shares with her storefront's other
customers is one enough accounts take; telling a person from her accounts
is the storefront's, and the documentation says so.

**What else the reviews found**, each reproduced, fixed and tested before
release:

- **A refused turn kept its conversation locked** (both reviews). On
  PostgreSQL her turn's bucket is taken in her lease's statement; when it
  refuses, how long she must wait is read after it — and a read that failed
  (a connection lost between the two) raised psycopg's own error, which the
  service does not take for the database failing to answer: 500, the lease
  neither given back nor owed, and the storefront's key told for 60 s that a
  turn was running. The read's failure is answered as a refusal now — 429,
  the lease given back — and counted, the process counting alone a while.
- **A missing `rate_limits` failed every turn on a token** (both reviews):
  the request's bucket fell back to the process, as since v82, but the turn's
  bucket, inside the lease's statement, failed the statement — 500, three of
  three. A lease statement that fails for her bucket, the database
  answering, is run again without it, her turns counted in the process.
- **A turn whose model was withdrawn spent one of her turns** on PostgreSQL —
  taken with the lease, before the model was looked up — and none on SQLite,
  whose transaction looked first. Her turn is taken after the model is
  found, and, taken in the lease's statement, given back with the lease.
- **A tenant whose burst is 0** — which refuses its own key every request —
  let its customers' tokens through: the token's statement had no such case.
- **A process's buckets past 10,000 names** were looked over whole for each
  new name while none had refilled — 5.2–6.0 ms a new customer at 10,000 to
  12,000 — and a bucket could be forgotten under a take on another thread.
  A look now waits until twice as many are held as the last one kept, and a
  bucket is taken under the lock; the remembered refusals the same.
- **A token refused because the key's refusal was remembered** was told the
  key's wait, not its own: 1,000 s where it needed 3,000 (the reserve's
  refill besides), so that it came back and was refused again (mutation
  review).

**The mutation review** made 114 mutants of the new code and its fixes; 40
passed every check. 37 have a check now — among them a digest of the user's
id alone, which put two storefronts' customers of the same long id in one
bucket; her wait computed at the tenant's rate; a lease statement that timed
out run again without her bucket, two timeouts before its 503; the heartbeat
forgetting after half an hour; `PASAR_CUSTOMER_TURNS_HOUR=inf` taken. Three
make no difference a check could see. Of the checks it proposed, those that
asked for a `Retry-After` to the second would have failed on a busy machine
— a wait shrinks by a second each second, whatever the rate — and one timed
a statement timeout against a bound 0.3 s from the next; each now checks a
few seconds' margin, or counts the statements run, and each mutant it was
written for still fails it.

**What else went wrong building it.** The first test of the turns' bucket
found a refused turn's lease kept on SQLite: it was given back through the
autocommit path, which is PostgreSQL's. When the fixes' defects were put
back into copies of the code to see their checks fail, every one passed: the
runner used to run a test alone (written in v89) imports the repository,
whatever directory it is run from, so each had been tested against code with
no mutant in it. Run on the copies, each failed; the mutation review, told to
use the runner as it was, had rewritten its paths first. And v89's 66,000-conversation
erasure check ran under the 10 s a request is given: on a machine busy with
three reviews, one of its statements outlasted it (7.4 s for the whole, on
the rerun, where it took 2.0 quiet) and all three reviews' first runs of the
suite, and one of this version's, failed in it. It runs with no bound now,
as the CLI's erasure does; the check is that every conversation is erased.

## 80. A batch that took them all

**What happened.** v91 erases a customer's conversations in one short
transaction that closes them and marks them `erasing`, and then a batch at
a time — a thousand conversations a transaction, so that no request's
transaction holds tens of thousands, as v89's did. Each batch was one
statement: `UPDATE conversations SET erasing = false WHERE conversation_id
IN (SELECT ... WHERE erasing LIMIT 1000 FOR UPDATE SKIP LOCKED) RETURNING`.
The tests passed on both databases, the plan test found it read by its
index, and a customer of 66,000 conversations was erased. Two of the
reviews found the batch was not one: on statistics taken while none of
hers was `erasing` — a deployment's, since a conversation is `erasing`
only between her closing and its batch — PostgreSQL planned it as a nested
loop that ran the subquery again for every row it updated; each run passed
over the rows already taken and locked the next, and the LIMIT was never
reached. A customer of 3,001 conversations went in one batch of 3,001; one
of 16,001 ran past the statement timeout (8 s): 503, all of them left
`erasing` — and every retention sweep after failed in turn, for every
tenant, as a sweep first finishes what an erasure left. The plan test had
analyzed with ten conversations `erasing`, which plans otherwise, and
looked only for the index's name, which the bad plan used too; the 66,000
counted what was erased, not the batches it took.

**Fix.** A batch is chosen and locked in a statement of its own — `SELECT
... LIMIT ... FOR UPDATE [SKIP LOCKED]` — and taken by id in the next. With
each conversation chosen comes its size by its counters (messages, tool
calls and actions), and a batch is also bounded at 20,000 of them, at
least one conversation: a thousand conversations of a thousand messages
each, the correctness review found, were past a request's bound in one
batch, and the watchdog then marked the database silent for the process's
other requests. The 66,000 check now runs on statistics analyzed before
her closing and counts the batches: 66, none over a thousand. Put back,
the one statement fails it (past the statement timeout).

**What else the reviews found**, each reproduced, fixed and tested before
release:

- **A digest gave back what was erased** (privacy review). An erased tool
  call kept its result's digest, which v89 documented as checkable against
  a guess. With the rest of a `get_payment` answer kept, 10,000 guesses
  gave a customer's card's last four digits back in 0.1 s — the digits v91
  erases. Replay runs no erased call; an erased call's digest is empty now.
- **A 200 with her text still there** (privacy and correctness reviews): a
  request's batches passed over a batch of hers a sweep held (SKIP
  LOCKED), and answered; had that batch rolled back, her text stayed until
  the next sweep, an hour on. A request waits for it now.
- **Her world erased once** (all three): asked again, a customer already
  erased was not — and in a rolling upgrade a v90 process, which does not
  know she is erased, opens her conversations and its tools write her words
  again. Her world is erased again if anything of hers was written since.
- **Tickets a v90 process writes name no customer**, and her erasure did
  not reach them (privacy review; found writing the documentation too):
  they are found by their payload now, erased and tagged.
- **A conversation's erasure answered "already erased"** for one her
  erasure had closed and not reached; it erases it now.
- **The erasing process kept her messages in its history cache** when a
  batch failed: it was told only once every batch had succeeded. It is told
  as they are closed.

**The second review**, of the fixes, found three of them wanting:

- **The batch's take read every batch's rows.** Taken by id, the take
  kept `AND erasing` — redundant, the rows locked by the statement that
  chose them — and on the same statistics PostgreSQL planned it by the
  partial index of every erasing conversation, with no condition on it:
  read whole for each batch. 120,000 conversations took 103 s, 97 of them
  in that statement (47 of its 120 runs past a second); by id alone, 5.8 s.
  The 66,000 check had passed at 36 to 58 s a run: it checked the erasure
  finished, not how long it took, and nobody read the time it printed. A
  check now EXPLAINs the take before her first batch, as sent and as a
  cached plan has it, and wants the primary key.
- **The digests erased before v91 stayed.** Her erasure in v91 finds no
  conversation of hers to close when v89's or v90's erased them all, and
  passed their calls by: with her world's card digits now erased, the
  digest of a `get_payment` call before still gave them back, in 0.02 s.
  0006 empties them, in a statement of its own.
- **The ids already taken were looked for in a list**: 120,000
  conversations, 38.6 s where a set took 5.9.
- **The erased conversations' count**: a conversation another eraser took
  between her closing and her batches was counted twice, and a sweep's
  finishing of a customer's erasure counted as retention. Each is counted
  once now, by whichever erases its text, and a sweep's finishing as the
  storefront's request.

Each fix's defect put back in a copy of the code — the take's condition,
0006 without the digests (on each database), the count by what was
closed, a sweep's finishing as retention or as nothing — six mutants, a
check failed for each.

It held otherwise: two erasures of the same customer, a sweep and a
conversation's erasure at once, seven rounds of them on 2,000 and 3,000
conversations — none left `erasing`, one `conversation.erased` each, no
text, and 19 deadlocks of the kind documented, each run again.

**The mutation review** made 118 mutants; 32 passed every check. One was
the fix above; twelve make no difference a check could see (a version not
advanced where her write_seq is, which every write is gated on; a float
not converted where no table has one); nineteen were gaps, each with a
check now — a refund's, a return's, a credit grant's or a voucher's reason
not erased (the test's customer had none), only the first chunk of her
orders, a snapshot's upsert unconditional, the closing not run again on a
deadlock, a call before a snapshot run by replay, 0006's `erasing` without
the database's default.

**What else went wrong building it.**

- **An opening that waited for every write.** An opening must wait for an
  erasure of hers under way, or it could commit a conversation after the
  erasure closed hers. It was first written reading her row `FOR SHARE` —
  which conflicts with her writes' `FOR NO KEY UPDATE` too: #75's check,
  that a write of hers in progress does not hold an opening up, failed in
  the full suite (503 after 8 s). The opening reads it `FOR KEY SHARE`, the
  lock its foreign key takes anyway, and the erasure takes `FOR UPDATE` —
  the one lock that conflicts with it, and the one #75 took off her writes:
  taken once an erasure, its deadlocks are retried.
- **A sweep that snapshotted every customer it met**, every batch: 991
  snapshots of 16 customers on a backlog, where 16 do. A first trial
  measured the sweep at half v90's rate, and the comment written with the
  fix said so; profiled, the snapshots took 0.8 s of a minute — the half
  was the machine, busy with the reviews. The comment says what was
  measured now.
- **The test's own reading.** The check of the tools on her erased world
  read a profile's fields where the tool nests them under `user`, and took
  `verify_identity`'s `ok` — the call worked — for whether it verified her.

## 81. A cap that refused the API's own largest message

**What happened.** v92 bounded a request's body before it is read (the
roadmap's item 7): a guard in front of the API checks the caller from the
headers, and refuses a body past `PASAR_MAX_BODY_BYTES` — by its
Content-Length before a byte of it is read, or as it streams. Its setting's
note said 65,536 bytes "fits a max-length 8,000-char UTF-8/escaped
message". It did not: a message of 8,000 characters — the most the API
takes — each an emoji, as Python's `json.dumps` writes it (two `\uXXXX`
escapes a character), is 96,015 bytes, and was refused 413 before the API
could say what it allows. One of 8,000 CJK characters, 48,015 bytes, was
taken: the note had counted one escape a character. The version also came
with no measurement and no documentation — the guard's claim, that a
refusal costs what its headers cost, was not measured — and the lint's
count went from 42 to 43 (`peft` imported in a test to see whether it is
installed).

The mutation review of v93, which took v92's guard too, found its checks
let mutants pass that a change could have made real: a body of exactly the
cap refused, a cap of 0 ("none") refusing every body, a body refused as it
streams not counted, `Bearer` followed by two spaces refused, and the
key cache's first look (`peek`, the guard's) taking a key after its time —
a revoked key a process had served taken for as long as the process ran.

**Fix.** The default is 131,072 bytes, and a test sends the largest
message the API takes — 8,000 emoji as `json.dumps` writes them — and
wants it answered, and one byte past the cap refused 413. The test imports
`peft` no more: it asks whether it is there (`importlib.util.find_spec`).
The guard is measured (SERVICE.md, "A body bounded before it is read
(v92)"): 19 MiB with no key, a wrong key, or its key and a body past the
cap, refused in under a millisecond with none of it read, where v91 read
all of it in 20–25 ms. Each of the mutants above has a check now that
fails with it.

**Lesson.** A bound's note said what it fits and nobody counted: the API's
own longest message, in the encoding its most common client writes, is the
first body to send through a body's cap. And a version is not done until it
is measured and written down; one that is merged without either is
measured and written down by the next.

## 82. A helpdesk that could stop everyone's tickets

**What happened.** v93 delivers the outbox's tickets: each process's relay
claims a batch of up to ten (five of a tenant at most, tenants in turn),
sends them one after another and writes what became of each. Its tests
passed on both databases. Three reviews tried to break it.

The security and correctness reviews each found, on their own, the same
first defect: a helpdesk's `Retry-After: ²` passes `str.isdigit()` — a
superscript two is a digit to Python — and `float()` then raises; so does
an HTTP date whose zone overflows. The exception left the send, the batch
and the relay's round: the ticket's outcome was never written (never given
up on, its attempts past the limit), the rest of the batch was neither sent
nor put back, and the rotation, which starts after the last tenant served,
put the bad tenant first again — every round. A tenant whose tickets shared
its batches was sent nothing: in 25 s of the relay's own thread, a working
helpdesk got none of three tickets. An operator could do the same by
mistake: a helpdesk at port 99999 was taken, and its send raised.

Then:

- **Her words sent after her erasure answered.** A claim read its tickets'
  payloads once and sent them one after another for up to 110 s: an erasure
  that committed during the first send rewrote the rest, and the relay sent
  them as it had read them — her address, after the 200.
- **A helpdesk that was down was sent everything.** Each ticket waited its
  own retries; the helpdesk none. A helpdesk answering 503 with
  `Retry-After: 60` and 2,000 tickets waiting was sent 400 requests, 80 a
  second, by one process; a helpdesk that hung took a bound from every
  tenant sharing its batches (200 tickets in 6 s alone, 55 beside it).
- **A send that outlived its lease.** The lease was taken from a clock read
  before the claim's connection was had: a claim that waited 3 s for it
  sent half its batch after the lease had ended, while a second relay
  claimed and sent the same five.
- **A blip of the database between a claim and its outcomes** left the
  untried tickets' attempts counted: after three, a ticket was given up on
  having been sent once.
- **Her erasure and a put-back deadlocked**, the erasure rewriting her
  tickets in the heap's order and a put-back locking them by id.
- **Two operators setting one tenant's helpdesk at once**: 31 of 40 answered
  500 on PostgreSQL (a duplicate key).
- **A 2xx counted as a failure** when its body was slow: the status had
  come, and the timeout during the body's read threw it away.
- **0007's default due time** was written in the migrating session's zone:
  `1970-01-01 00:00:00+07:30` on a server whose zone was not UTC.
- **A refused URL quoted part of its host** (`xn--a.example`'s codec error),
  and `Pasar-Event-Id`, which the docs said to drop repeats by, was not
  signed; tickets went over `http://` to any host.

The mutation review made 156 mutants; 60 passed every check. Nine make no
difference a check could see (a comparison not in constant time, a filter
another filter already makes). 51 were gaps: no test had three tenants due
at once — two at five each fill a batch, so neither the rotation nor the
cap was ever binding, and flipping either passed; any function at all
passed as the key's derivation, the relay and the key shown being the same
function; the notice's due time read with `min` for `max` passed, the test
having one ticket of hers when it looked; the relay's secret could be shown
by the settings' endpoint; two mutants hung the suite rather than failing
it (a lease that did not move: `once()` claimed the same ticket forever).

**Fix.** Each, with a check that fails with it put back:

- `Retry-After` is ASCII digits or a date that parses; a send that raises
  anything is a failed attempt named by its exception's type; a statement
  that fails mid-batch puts the batch's untried tickets back, no attempt
  counted; a port is 1 to 65535.
- A ticket is read again just before it is sent, as it is then and only if
  it is still this claim's: one her erasure rewrote is sent erased, one the
  operator acknowledged or another relay claimed is not sent.
- A helpdesk waits: its failures in a row and when it is next sent to are
  its own (`helpdesks.failures`, `paused_until`), 10 s doubled each
  failure, a longer Retry-After; a claim passes it by meanwhile, and the
  rest of its batch is put back untried. The review's helpdesk answering
  503 was sent one request in 5 s, where it was sent 400; the tenant beside
  one that hangs had its 200 delivered in 6 s, where it had 55.
- A send begins only two bounds or more before its lease ends, by the clock
  that set the lease; the whole send — the name's lookup too — is bounded
  by asyncio's `wait_for`. Her notice is due a minute after the lease of
  any ticket of hers being sent, for clocks that differ.
- Her erasure rewrites her tickets in id order, as a put-back locks them; a
  put-back that deadlocks is run again.
- A helpdesk is set with its tenant's row locked; a 2xx is its status; 0007
  writes its default in UTC; a URL's parts are read where a failure is
  caught, and a URL is https, or http to this host alone; receivers drop a
  repeat by the body's `event_id`, which is signed.
- A relay's round ends when a ticket it tried comes back in it, so that a
  lease that does not move fails the suite instead of hanging it.

The 51 gaps and the two mutants of the fixes the fixes' own checks let
pass (a helpdesk's wait counted by the ticket's attempts, an outcome
counted when its statement wrote nothing) each have a check now, run
against its mutant on a copy: 53 of 53 fail.

What was not fixed is documented as a bound (SERVICE.md, "An outbox relay
(v93)"): the poller's listing reads every waiting ticket of the tenants
with a helpdesk (11 ms and 2,126 buffers at 100,000 waiting); a claim's
cost grows with the tenants that have one (PostgreSQL 1.05 ms at 1,000,
4.5 ms at 5,000; SQLite 18 and 90 ms); a batch's sends are one after
another; the clocks are the processes' own.

**Lesson.** `str.isdigit()` is not "ASCII digits", and an exception the
relay did not expect was the one that took the most down: the loop that
serves every tenant has to survive any one of them. And a check of an
order or a cap needs more than one batch's worth: two tenants at five
each is exactly ten, and the rotation and the cap were never tested at
all.

## 83. A budget that doubled a turn's statements

**What happened.** v94 timed every endpoint, looking for what was slow. The
request path was not: a turn 2.6 ms at the median, 2.3 ms of the server's
CPU, a few round trips each. What was slow was what nobody had measured,
because the load test never set it: a tenant with a daily budget. Before
every turn, in its lease's statement, and before every step the service
summed the tenant's ledger of the day. The load test, given a budget
(`--daily-budget`, added for this), showed 20.0 statements a turn where a
turn without one ran 10.7 — each step's sum was a connection of its own,
BEGIN, the sum, ROLLBACK — 120 turns a second where 195, and the sum grew
with the day: a turn 164 ms with a million ledger rows that day. Every
version since v84 had counted its statements on tenants with no budget;
v84's "one statement a step" had never been true of a tenant with one.

The rewrite failed twice on its way:

- **A summary that deadlocked.** The first `spend_days` kept 16 rows a
  tenant, day and model, a ledger row adding to the row its id chose
  (`entry_id % 16`), so that a busy tenant's calls would not wait on one
  row. Eight writers inserting 25 ledger rows a transaction deadlocked at
  once: each transaction's ids cycled through the same 16 rows in an order
  of its own. A session's own row (`pg_backend_pid() % 16`) is the same
  row for all of a transaction's inserts; on SQLite, which has one writer,
  the id stays.
- **A relay sent at once to a helpdesk that took five.** Fifteen tickets
  at once to the test's stand-in helpdesk delivered ten: Python's
  `socketserver` listens with a backlog of 5, and the kernel refused the
  rest. The stand-ins (the test's and the load test's) listen with 128. A
  real helpdesk that refuses connections fails those tickets as before,
  and is paused as for one failure.

And one change measured and taken out: keeping fifty connections where
httpx keeps twenty sent fewer tickets a second (1,217–1,226 where
1,315–1,334), not more.

Then two reviews tried to break it. The correctness review reproduced
seven defects:

- **A statement that waited stopped every tenant's sends.** The relay ran
  its statements on its event loop. One tenant's outcome waited on a row
  her erasure held; when the loop came back, another tenant's send, whose
  helpdesk had answered 2xx at 5 s of a 10 s bound, was cut at its bound,
  recorded a Timeout, tried again — sent twice — and its helpdesk paused.
  v93, one send at a time, never had two in flight. The statements now run
  on a thread of the relay's own, one at a time.
- **Hung lookups starved a healthy helpdesk.** A name's lookup runs on the
  loop's default executor, 14 threads here: three tenants whose resolver
  hung took them all with their 15 lookups, and a fourth tenant's tickets,
  to a helpdesk that answered, timed out and paused it. The relay's loop
  has an executor of twice a claim's sends.
- **0008 counted rows twice on SQLite.** Alembic's SQLite connection
  commits DDL that no DML has begun a transaction for: the trigger was
  committed before the sum began, and a row written between was summed by
  both (6 runs of 68 with a writer at once). The sum now runs first,
  holding the write lock; the trigger is made inside it.
- **A turn across midnight stopped on yesterday's spend.** The spend a
  turn carries from its last statement was of the day it was read for; at
  00:00:05 the turn stopped on what it had spent at 23:59:50. It is kept
  with its day, and read again once the day has turned.
- **A failed helpdesk sent four at once.** Its first ticket alone, the rest
  if it was delivered — but if the first was no longer the claim's
  (acknowledged by the operator), the rest went at once to a helpdesk that
  was down. Now one at a time until one is delivered.
- **A v94 process before `migrate` answered ready and failed every turn**
  (`UndefinedTable spend_days`). `/readyz` asks for spend_days.
- **One call more past a budget than v93.** A turn checks against what its
  last statement said: another turn's call that ended between is seen a
  step later. Documented, not changed — it is the statement a step v94
  saved.

The mutation review wrote 146 mutants of the new code: 101 failed a
check, 10 make no difference a check could see, 35 passed every check of
the suite on both databases. Among them: the lease a bound shorter or
longer; a ticket that fails while another relay has claimed it written as
the first relay's retry, over the second's lease; the delivery time taken
before the helpdesk answered; a new event loop each claim — no test's
helpdesk kept a connection open, so none saw the pooled connection bound
to the loop before; every shard 0 on PostgreSQL — the eight writers
checked deadlocks, which one row never has; schema.py's sum of a ledger
already written never run by any test; and a daily budget whose every
edge — spent equal to it, a call that reaches it exactly, yesterday's
spend, another tenant's — no test came near, because each test's budget
was far from what was spent. Each has a check now (`test_v94_gaps`),
ported from the review's own and seen to fail with its mutant.

**What was learned.** A measurement covers what its runs set. The load test
had every knob of a turn but the one a paying tenant would set; a
benchmark of the path every request takes said nothing of the path a
budget adds. The load test now has `--daily-budget`, and the suite checks
that a turn with a budget runs the statements of one without. And doing
things at once moves what one thing can do to the others: a statement, a
lookup, a thread pool that one send at a time never filled.

## 84. A prefix that changed at every turn

**What happened.** The roadmap's first item read "prompt caching per
conversation on providers that support a key, and the policy's preload/JIT
choice per tenant — both measured in the benchmark, neither wired here".
Three parts of that sentence were not so.

- **The keys were already sent.** The service has built its requests with
  the benchmark's own backends since v81: xAI's `x-grok-conv-id` (v56) and
  OpenCode Go's `x-opencode-session` (v73) reach those providers on every
  call of the service's too. DeepSeek, Z.ai and MiMo cache a prompt's
  prefix with no key. What a key cannot do is serve a prefix that is not
  the same bytes — and on PostgreSQL it was not.
- **JIT was never measured.** The benchmark's traces hold 19,401 episodes in
  preload, 4,599 in preload-named and none in jit: the RUNBOOK's serving
  bars have one for it (`scripts/serving_bars.py`, `jit-radix`), built
  for a GPU run that has not been made.
- **Claude was not cached.** The unit economics in SERVICE.md priced every
  model with nine in ten prompt tokens cached. The benchmark's own runs of
  Claude Haiku 5.5 through OpenCode Go had 0.9% of theirs cached (59,392 of
  6,516,353), where its eleven other models had 56–88%: Anthropic's
  messages API caches only up to a block marked `cache_control`, and the
  backend marks none. Its row said $0.00095 a conversation; at the share
  its runs had, $0.0037 — the "none cached" column.

The bytes: a conversation's messages are kept in PostgreSQL, a tool call's
arguments as JSONB, which keeps an object's keys shorter first — `cancel_order`'s
`{"order_id", "reason"}` comes back `{"reason", "order_id"}`. Within its
turn the service sent the model's order; from the next turn on, the
history it kept or read back, in JSONB's. The next turn's first request
differed from the request before it at the first message with a call
whose arguments JSONB reorders — nine of the agent's twenty tools,
their arguments in the order their schemas list them — and a prefix
cache served nothing past it. SQLite's JSON text keeps the order it is
given: there it held. It was found by comparing, request by
request, what a conversation sent with what it had sent before; no check
had ever looked at the bytes a provider is sent from one turn to the next,
only at what was stored.

Then two reviews tried to break it. The correctness review sent each
request through the benchmark's own backends to a provider on the wire —
arguments JSONB writes its own way (1.0, -0.0, 1e20, a twenty-digit
integer, a NUL, nested objects, keys in other scripts), malformed and
empty arguments, several calls a step, a turn stopped at its steps, a
provider's error and the fallback reply, a crash's unanswered call
answered a turn later — and found every request of a conversation
beginning with the one before it, on both databases; the same probe on
v94 found the break in all three APIs. It reproduced three defects:

- **A cache write charged as input.** Marked, Claude's provider writes
  the new part of each prompt to its cache and bills it at 1.25 times
  its input; the benchmark's parse counts those tokens in the prompt, so
  the ledger charged them as input. A conversation of nine requests within
  five minutes was charged 13.3% under its bill; a turn of one step after
  the cache had lapsed, 20% under — a turn that, marked, costs 25% more
  than unmarked. The ledger now keeps what was written
  (`cache_write_tokens`) and charges it at the price's write rate, where
  the book has one.
- **A load-test run labelled with a mode its server did not take.**
  `--policy-mode` set each tenant's own mode, which a v94 server
  ignores: a run beside v94 compared preload with jit under one label. It
  sets the deployment's mode too.
- **A mode the database took and no opening could.** Written by hand,
  `'JIT'` failed every opening of its tenant with a 500. The column is
  checked.

The mutation review wrote 145 mutants of the new code: 102 failed a
check, 17 make no difference a check could see, 26 passed every check of
the suite on both databases. Among them: a step of two calls sent on
with its first call alone, or with the two the other way round — every
step of the new check made one call —; a deployment whose own mode is
not preload taken for preload — every test's deployment was —; the CLI's
`policy` setting back the mode it was asked to show; the models file's
default read loosely from a URL (a host that ends in Anthropic's name
marking, a port turning it off); `cache_marks: 1` taken for true. Each
has a check now (`test_v95_gaps`), seen to fail with its mutant; the
fixes' 21 mutants were each caught.

**What was learned.** A roadmap line is a claim like any other, and is
measured before it is built: of its three, one was already done, one
had never been measured, and the one that had — a cache share — was
measured for every model but read for none. And a provider's cache is
served by bytes, not by meaning: a store that keeps the meaning and
changes the bytes costs a cache nothing a test of the store can see —
and a test of the bytes sees only the requests it makes: one call a
step could not show a step of two.

## What this list is for

Two things.

**In the README**, it is evidence the project was built rather than generated.
Anyone can produce a clean repo; a specific, load-bearing failure list is hard
to fake.

**In an interview**, #1, #6, #26 and #30 are the ones to tell. #1 because the
bug class — silent corruption invisible at the default configuration — is the
one senior engineers actually worry about, and because the fix came from a
*guarantee* rather than from code review. #6 because "my benchmark penalised
the better model until I found the ambiguity" demonstrates the instinct that
separates people who build evals from people who run them. #26 because a
measured bias, three runs of fixes and a false headline all came from one
unchecked pattern list, and one printed line per case settled it. #30 because
it is #6 at training time: the fine-tune learned the checker's quirk, the
quirk had ranked the models the wrong way round, and replaying the recorded
episodes measured all of it without a GPU.
