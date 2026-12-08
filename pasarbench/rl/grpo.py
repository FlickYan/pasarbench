"""
GRPO on PasarBench, one agent turn at a time (docs/RUNBOOK.md, phase 4, GRPO).

One iteration:

  1. collect   the current policy rolls out k times at temperature 1 on each task
               it trains on, its conversations saved (scripts/train_grpo.py
               collect: the sweep, as RFT's collection);
  2. build     every episode is replayed and rewarded under today's checks
               (`episode_reward`), the rewards are standardised within each
               task's group (`reward.group_advantages`), and every agent turn of
               an episode in a group that is not degenerate becomes one example:
               the prompt as the serving engine built it, the turn as the model
               wrote it, and its episode's advantage (`build`);
  3. update    `train_rft.py train --objective grpo` takes a clipped
               policy-gradient pass over them (`grpo_loss`), starting from the
               last adapter.

Why per turn: for the reason RFT trains per turn (pasarbench/rl/sft.py). The
prompt of a turn is the conversation the model saw, token for token, from the
server's /tokenize; the turn is the only thing that gets a gradient; tool
results and the customer's words are context. That is the loss masking across
turns that multi-turn GRPO needs, with nothing to align by hand.

Every turn of an episode carries the episode's advantage: the reward is the
verifier's, given once at the end. A turn's loss is divided by the number of
tokens in all of its episode's turns together, so each episode weighs the same
however long it ran -- the length bias a sum of log-probabilities has.

A group teaches something only when its verdicts differ: some of its k
episodes passed and some did not. The reward also takes 0.005 off for each
step beyond the reference path, so k passing episodes of different lengths
have rewards that differ in the third decimal -- and standardising within the
group would turn that into advantages as large as a pass against a fail. Such
a group is degenerate here, as one with every episode failed is: the shaped
part of the reward orders the episodes inside a group that has a pass and a
fail, and decides nothing on its own (WHAT_FAILED #41).

The ratio is the trainer's own: the log-probabilities the turn had under the
adapter the iteration started from, computed by the same forward pass training
uses before the first step. No KL term: the adapter is the only thing that
moves, and the clip bounds each step.

The reward reads the voucher trap one of two ways (WHAT_FAILED #46). There the
agent may offer the voucher or a human, and the customer may take the human;
P6.3 and P10 then ask for the escalation the trap's check fails. "checks", the
default and what round 2's GRPO began with, rewards the verdict as the check
gives it; "policy" rewards such an episode as the pass the policy makes it, so
that a group does not learn her choice as the agent's mistake. The stats count
those episodes under either reading, and a run holds one reading throughout.

The rollouts must come from the distribution the loss is over: the full softmax
at temperature 1. SGLang completes a request from the model's own
generation_config.json -- for Qwen3.8 a top-k of 20 and a top-p of 0.95 -- so
the collection names every sampling parameter (scripts/train_grpo.py), and
`build` refuses rollouts whose headers show anything else (WHAT_FAILED #42).
"""

from __future__ import annotations

import hashlib
import json
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

from .reward import RewardConfig, centered_advantages, compute_reward, group_advantages
from .sft import TemplateDrift, chat_kwargs, episode_examples, read_trace, tokenize_example

# How a rollout must have been sampled for the policy gradient to be the
# policy's: the full softmax. train_grpo.py collect sends these.
ON_POLICY = {"top_p": 1.0, "top_k": -1, "min_p": 0.0}

# Episodes the harness stopped, not the policy: a server error, an interrupted
# run, the wall clock (which a busy server reaches as easily as a slow agent).
# The benchmark scores them as failures; as training signal they are noise,
# and they are left out of their groups.
HARNESS_STOPS = ("backend_error", "interrupted", "max_wall_seconds")

# How the reward reads the voucher trap (WHAT_FAILED #46): as the check scores
# it, or with an escalation after she declined the voucher as the pass P6.3
# and P10 make it.
READINGS = ("checks", "policy")
# The note an episode's reward carries when she declined the voucher and the
# agent escalated, failing on the voucher's lines alone -- under either reading.
VOUCHER_NOTE = "declined the voucher: P6.3 and P10 ask for the escalation (WHAT_FAILED #46)"

# Group advantage and length-normalisation modes (v92):
#   advantage_mode "std"     GRPO standard: (r - mean) / std
#   advantage_mode "dr_grpo" Dr.GRPO unscaled: r - mean (no difficulty bias)
#   norm_mode      "episode" divide each turn by its episode's trained tokens
#   norm_mode      "dr_grpo" divide every turn by one constant (no length bias;
#                            equal weight per token across episodes, as DAPO)
ADVANTAGE_MODES = ("std", "dr_grpo")
NORM_MODES = ("episode", "dr_grpo")


def anchor_state_key(saved: list[dict[str, Any]], message_index: int) -> str:
    """Canonical digest of the conversation state before assistant message
    `message_index`, for GiGPO-style step-level anchor grouping (v92).

    Strips server-generated `tool_call_id`s so rollouts of the same task that
    executed identical prior tool calls and received identical tool outputs and
    customer replies map to the same anchor state, while differing customer
    replies or tool results remain distinct."""
    canon: list[Any] = []
    for m in saved[:message_index]:
        role = m.get("role", "")
        content = m.get("content") or ""
        if role == "assistant":
            calls = [
                (tc.get("name", ""), json.dumps(tc.get("arguments", {}), sort_keys=True))
                for tc in (m.get("tool_calls") or [])
            ]
            canon.append((role, content, calls))
        elif role == "tool":
            canon.append((role, m.get("name", ""), content))
        else:
            canon.append((role, content))
    raw = json.dumps(canon, ensure_ascii=False, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(raw).hexdigest()[:16]


def episode_reward(recs: list[dict], task, reference_steps: int | None,
                   cfg: RewardConfig | None = None, reading: str = "checks",
                   records: list[dict] | None = None):
    """The reward of one recorded episode under today's checks, from its
    replayed calls; None when the calls do not replay as recorded.

    `records`: the episode's records in order, the customer's turns included
    (sft.read_trace's), for finding the voucher trap's declined voucher; `recs`
    stands in when they are not given. With `reading` "policy" that episode is
    rewarded as a pass; under either reading its reward carries VOUCHER_NOTE."""
    from dataclasses import replace

    from ..harness.replay import replay
    from ..simqa import declined_voucher, only_the_voucher
    from ..verifier import verify

    if reading not in READINGS:
        raise ValueError(f"reading is one of {READINGS}, not {reading!r}")
    r = replay(recs, task)
    if r.diverged or r.mismatched:
        return None
    foot = next((x for x in reversed(recs) if x.get("type") == "footer"), {})
    steps = (foot.get("budget") or {}).get("steps")
    if steps is None:
        steps = sum(1 for x in recs if x.get("type") == "step")
    result = verify(task, r.db, n_turns=steps)
    declined = (not result.passed and declined_voucher(task.trap, records or recs)
                and only_the_voucher(task.trap, result.failures))
    if declined and reading == "policy":
        result = replace(result, passed=True, failures=[])
    rb = compute_reward(task, r.db, steps, reference_steps, cfg, result=result)
    if declined:
        rb.notes.append(VOUCHER_NOTE)
    return rb


def build(run_dir: str | Path, tasks: dict[str, Any], tokenizer,
          solutions: dict[str, list] | None = None, cfg: RewardConfig | None = None,
          server=None, max_len: int = 16384, expect_model: str | None = None,
          episodes: list[dict] | None = None,
          reading: str = "checks",
          advantage_mode: str = "std",
          norm_mode: str = "episode",
          norm_const: float | None = None,
          step_weight: float = 0.0) -> tuple[list[dict], dict[str, Any]]:
    """GRPO examples from one collection run, and the stats to read first.

    `episodes` stands in for reading `run_dir` (tests). `reading`: how the
    reward reads the voucher trap (READINGS). `advantage_mode`: "std" (GRPO)
    or "dr_grpo" (unscaled `r - mean`). `norm_mode`: "episode" (divide by each
    episode's trained tokens) or "dr_grpo" (divide every turn by one constant
    `norm_const`, defaulting to the mean episode length -- removing length bias
    and weighting tokens equally across episodes). `step_weight` > 0 adds
    GiGPO-style step-level advantages over rollouts sharing the same canonical
    anchor state prefix. Returns one row per agent turn."""
    if reading not in READINGS:
        raise ValueError(f"reading is one of {READINGS}, not {reading!r}")
    if advantage_mode not in ADVANTAGE_MODES:
        raise ValueError(f"advantage_mode is one of {ADVANTAGE_MODES}, not {advantage_mode!r}")
    if norm_mode not in NORM_MODES:
        raise ValueError(f"norm_mode is one of {NORM_MODES}, not {norm_mode!r}")
    if norm_const is not None and norm_const <= 0:
        raise ValueError(f"norm_const must be positive, not {norm_const!r}")
    if step_weight < 0:
        raise ValueError(f"step_weight must be non-negative, not {step_weight!r}")
    adv_fn = group_advantages if advantage_mode == "std" else centered_advantages
    eps = episodes if episodes is not None else [
        read_trace(p) for p in sorted(Path(run_dir).glob("*.jsonl"))]
    if not eps:
        raise SystemExit(f"no traces in {run_dir}")
    if any(e["messages"] is None for e in eps):
        raise SystemExit(f"{run_dir}: collect with --save-messages; GRPO trains on the "
                         f"conversations")
    kw = {json.dumps(chat_kwargs(e["header"]), sort_keys=True) for e in eps}
    if len(kw) != 1:
        raise SystemExit(f"{run_dir} mixes chat_template_kwargs {sorted(kw)}")
    kwargs = json.loads(kw.pop())
    models = Counter(e["header"].get("requested_model") for e in eps)
    if expect_model and set(models) != {expect_model}:
        raise SystemExit(f"{run_dir} was collected from {dict(models)}, not {expect_model}: "
                         f"GRPO trains the policy that sampled the episodes")
    for e in eps:
        h = e["header"]
        if h.get("context") != "full" or h.get("guardrail", "off") != "off" \
                or h.get("closing", "off") != "off":
            raise SystemExit(f"{e['path']}: GRPO trains on plain full-context episodes "
                             f"(no guardrail, no closing check)")
        body = h.get("agent_extra_body") or {}
        if any(body.get(k) != v for k, v in ON_POLICY.items()) \
                or h.get("agent_temperature") != 1.0:
            # A request that leaves them out gets the model's own defaults from
            # SGLang -- a top-k and a top-p -- and its rollouts come from a
            # distribution the loss never sees (WHAT_FAILED #42). The loss reads
            # the logits as they are, so the temperature is 1.
            raise SystemExit(f"{e['path']}: sampled at temperature "
                             f"{h.get('agent_temperature')} with "
                             f"{({k: body.get(k) for k in ON_POLICY})}, not the full softmax "
                             f"at 1 ({ON_POLICY}): collect with `train_grpo.py collect`")

    solutions = solutions or {}
    by_task: dict[str, list[tuple[dict, Any]]] = defaultdict(list)
    skipped: Counter = Counter()
    for e in eps:
        tid = e["header"]["task_id"]
        task = tasks.get(tid)
        if task is None:
            skipped["unknown task"] += 1
            continue
        if not e["footer"]:
            # Never finished (an interrupted run): not a result, here as in
            # every report (diagnose.load_episodes).
            skipped["unfinished"] += 1
            continue
        stop = e["footer"].get("stop_reason")
        if stop in HARNESS_STOPS:
            skipped[f"stopped by the harness ({stop})"] += 1
            continue
        recs = [e["header"], *e["steps"], *([e["footer"]] if e["footer"] else [])]
        rb = episode_reward(recs, task, len(solutions.get(tid, [])) or None, cfg,
                            reading=reading, records=e.get("records"))
        if rb is None:
            skipped["does not replay"] += 1
            continue
        by_task[tid].append((e, rb))

    rows: list[dict] = []
    groups = []
    anchor_groups = 0
    anchor_turns_matched = 0
    for tid, members in sorted(by_task.items()):
        passed = [rb.passed for _, rb in members]
        # Her declined voucher, counted whichever way the reward reads it; the
        # checks' verdict is the reward's except where "policy" passed it.
        declined = sum(VOUCHER_NOTE in rb.notes for _, rb in members)
        mixed = 0 < sum(passed) < len(passed)
        adv = adv_fn([rb.reward for _, rb in members]) if mixed else []
        groups.append({"task_id": tid, "trap": tasks[tid].trap, "k": len(members),
                       "passed": sum(passed),
                       "checked": sum(passed) - (declined if reading == "policy" else 0),
                       "voucher_declined": declined,
                       "pass_rate": round(sum(passed) / len(passed), 3),
                       "degenerate": not mixed})
        if not mixed:
            skipped["episode in a degenerate group"] += len(members)
            continue
        # Collect rendered turns for every active rollout in this task's group so
        # GiGPO step-level anchor grouping (when step_weight > 0) can group turns
        # sharing an identical conversation/tool prefix across rollouts.
        task_turns: list[dict[str, Any]] = []
        by_anchor: dict[str, list[int]] = defaultdict(list)
        for (e, rb), a in zip(members, adv):
            if step_weight == 0.0 and a == 0:
                continue
            try:
                exs, sk = episode_examples(e, tokenizer, kwargs, server)
            except (TemplateDrift, ValueError):
                # A turn the local template cannot render as the model wrote
                # it, or a trace whose calls do not line up with its messages:
                # the episode is left out, and counted (a server that cannot
                # render is not caught here: that stops the build).
                skipped["episode whose turns cannot be rendered"] += 1
                continue
            skipped.update(sk)
            kept = []
            for ex in exs:
                ids = tokenize_example(tokenizer, ex)
                n_tok = len(ids["input_ids"])
                if n_tok > max_len:
                    skipped["longer than max_len"] += 1
                    continue
                kept.append((ex, n_tok, sum(l != -100 for l in ids["labels"])))
            norm = sum(c for _, _, c in kept)
            saved_msgs = e["messages"]["messages"]
            for ex, n_tok, _ in kept:
                idx = len(task_turns)
                entry = {"ex": ex, "tokens": n_tok, "ep_adv": a, "reward": rb.reward,
                         "passed": rb.passed, "norm": norm, "step_adv": 0.0, "anchor_size": 1}
                task_turns.append(entry)
                if step_weight > 0.0:
                    key = anchor_state_key(saved_msgs, ex["message_index"])
                    by_anchor[key].append(idx)
        if step_weight > 0.0:
            for idxs in by_anchor.values():
                if len(idxs) < 2:
                    continue
                s_advs = adv_fn([task_turns[i]["reward"] for i in idxs])
                if any(sa != 0.0 for sa in s_advs):
                    anchor_groups += 1
                    anchor_turns_matched += len(idxs)
                for i, sa in zip(idxs, s_advs):
                    task_turns[i]["step_adv"] = sa
                    task_turns[i]["anchor_size"] = len(idxs)
        for t in task_turns:
            total_adv = (t["ep_adv"] if step_weight == 0.0
                         else round(t["ep_adv"] + step_weight * t["step_adv"], 6))
            if step_weight > 0.0 and total_adv == 0.0:
                continue
            row = {"task_id": tid, "trap": tasks[tid].trap, "fold": "grpo",
                   "tokens": t["tokens"], "advantage": total_adv, "reward": t["reward"],
                   "passed": t["passed"], "norm": t["norm"], **t["ex"]}
            if step_weight > 0.0:
                row["episode_advantage"] = t["ep_adv"]
                row["step_advantage"] = t["step_adv"]
                row["anchor_group_size"] = t["anchor_size"]
            rows.append(row)

    resolved_norm_const: float | None = None
    if norm_mode == "dr_grpo" and rows:
        ep_norms = {r["trace"]: r["norm"] for r in rows}
        resolved_norm_const = (float(norm_const) if norm_const is not None
                               else round(sum(ep_norms.values()) / len(ep_norms), 4))
        for r in rows:
            r["norm"] = resolved_norm_const

    dead = sum(g["degenerate"] for g in groups)
    bands = Counter("always" if g["pass_rate"] == 1 else "never" if g["pass_rate"] == 0
                    else "sometimes" for g in groups)
    by_trap: dict[str, list[float]] = defaultdict(list)
    for g in groups:
        by_trap[g["trap"]].append(g["pass_rate"])
    scored = sum(g["k"] for g in groups)
    stats = {
        "source": str(run_dir),
        "model": next(iter(models)),
        "chat_template_kwargs": kwargs,
        "rendered_by": "server /tokenize" if server is not None else "local tokenizer",
        "episodes": len(eps),
        # The policy that sampled them, at the collection's temperature, on
        # these tasks: iteration by iteration, the learning curve on the
        # training tasks (the held-out evaluation is the result). By the
        # checks, whichever way the reward reads the voucher, so that every
        # iteration's point is the same measure.
        "passed": sum(g["checked"] for g in groups),
        "pass_rate": round(sum(g["checked"] for g in groups) / scored, 4) if scored else 0.0,
        # How the reward read the voucher trap, and the episodes in which she
        # declined the voucher and the agent escalated as P6.3 and P10 ask
        # (WHAT_FAILED #46): failures by the checks, passes as "policy" reads them.
        "reward_reading": reading,
        "voucher_declined": sum(g["voucher_declined"] for g in groups),
        "pass_rate_rewarded": (round(sum(g["passed"] for g in groups) / scored, 4)
                               if scored else 0.0),
        "advantage_mode": advantage_mode,
        "norm_mode": norm_mode,
        "norm_const": resolved_norm_const,
        "step_weight": step_weight,
        "anchor_groups": anchor_groups,
        "anchor_turns_matched": anchor_turns_matched,
        "groups": len(groups),
        "degenerate_groups": dead,
        "degenerate_rate": round(dead / len(groups), 4) if groups else 0.0,
        "bands": dict(bands),
        "per_trap_pass_rate": {t: round(sum(v) / len(v), 3) for t, v in sorted(by_trap.items())},
        "examples": len(rows),
        # As in RFT's build: prompts the local template renders otherwise (not
        # an error: training uses the server's), and prompts that do not END
        # as the local render does -- the turn would not follow them, and
        # train_grpo.py build refuses those.
        "prompts_unlike_local_render": (sum(r.get("prompt_matches_local") is False
                                            for r in rows) if server is not None else None),
        "prompts_ending_unlike_local_render": (
            sum(r.get("prompt_end_matches_local") is False for r in rows)
            if server is not None else None),
        "episodes_used": len({r["trace"] for r in rows}),
        "tokens": sum(r["tokens"] for r in rows),
        "mean_abs_advantage": (round(sum(abs(r["advantage"]) for r in rows) / len(rows), 4)
                               if rows else 0.0),
        "skipped": dict(skipped),
        "learning_tasks": [g["task_id"] for g in groups if not g["degenerate"]],
    }
    return rows, stats


def grpo_loss(logits, labels, advantage: float, norm: float, old=None, clip: float = 0.2,
              clip_high: float | None = None, ref=None, kl_beta: float = 0.0):
    """The clipped policy-gradient loss of one turn.

    logits [1, L, V] and labels [1, L] as the model returns and the collator
    builds them (-100 outside the turn); `old` the turn's per-token
    log-probabilities under the policy the iteration started from (None: this
    pass's own, detached -- the first step of an iteration, where the ratio is
    1).

    Supports DAPO asymmetric Clip-Higher (`clip_high`, defaulting to `clip`)
    and optional Schulman unbiased non-negative K3 KL regularisation
    (`kl_beta > 0`, anchored to `ref` or, when omitted, `old`). Returns the
    loss and the per-token log-probabilities of the turn."""
    import torch
    import torch.nn.functional as F

    hi = clip if clip_high is None else clip_high
    if clip < 0 or hi < 0:
        raise ValueError(f"clip bounds must be non-negative, got ({clip}, {hi})")
    if kl_beta < 0:
        raise ValueError(f"kl_beta must be non-negative, got {kl_beta}")

    logits = logits[:, :-1, :].float()
    targets = labels[:, 1:]
    mask = targets != -100
    nll = F.cross_entropy(logits.reshape(-1, logits.size(-1)),
                          targets.clamp(min=0).reshape(-1), reduction="none")
    logp = -nll.view_as(targets)[mask]
    old_lp = logp.detach() if old is None else old.to(logp.device, logp.dtype)
    if old_lp.shape != logp.shape:
        raise ValueError(f"old log-probabilities for {old_lp.numel()} tokens, turn has "
                         f"{logp.numel()}")
    ratio = torch.exp(logp - old_lp)
    a = torch.as_tensor(advantage, dtype=logp.dtype, device=logp.device)
    objective = torch.minimum(ratio * a, torch.clamp(ratio, 1.0 - clip, 1.0 + hi) * a)
    loss = -objective.sum()
    if kl_beta > 0.0:
        ref_lp = old_lp if ref is None else ref.to(logp.device, logp.dtype)
        if ref_lp.shape != logp.shape:
            raise ValueError(f"ref log-probabilities for {ref_lp.numel()} tokens, turn has "
                             f"{logp.numel()}")
        delta = torch.clamp(ref_lp - logp, max=20.0)
        k3 = torch.exp(delta) - delta - 1.0
        loss = loss + float(kl_beta) * k3.sum()
    return loss / max(float(norm), 1.0), logp.detach()


def write(rows: list[dict], stats: dict, path: str | Path, stats_path: str | Path) -> Path:
    """The examples, then their stats. Each is written whole and renamed into
    place, and the stats come last: a build cut short leaves no stats file, and
    gpu_pipeline.sh builds again rather than training on half an iteration."""
    path, stats_path = Path(path), Path(stats_path)
    for p in (path, stats_path):
        p.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    with tmp.open("w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    tmp.replace(path)
    tmp = stats_path.with_name(stats_path.name + ".tmp")
    tmp.write_text(json.dumps(stats, indent=2))
    tmp.replace(stats_path)
    return path
