"""
    python -m pasarbench.service migrate                 schema to the latest revision, prices
    python -m pasarbench.service create-tenant acme --name "Acme Mart" [--world demo]
                                 [--daily-budget-usd 25] [--retention-days 90]
                                 [--policy-mode preload|preload-named|jit]
                                 a tenant, its world, its first key
    python -m pasarbench.service create-key acme         another key (shown once)
    python -m pasarbench.service revoke-key key_...
    python -m pasarbench.service create-token-key acme   a key its storefront signs customers'
                                 tokens with (v88; PASAR_TOKEN_SECRET set; shown once)
    python -m pasarbench.service revoke-token-key tk_...
    python -m pasarbench.service customer-token --key-id tk_... --user U002 [--seconds 600]
                                 [--model M] [--market SG]  a token, signed as a storefront
                                 would (the key from PASAR_TOKEN_KEY): for a try
    python -m pasarbench.service serve [--host 0.0.0.0] [--port 8000] [--workers N]
                                 N: PASAR_WORKERS, else 1 -- processes sharing the limits
    python -m pasarbench.service replay acme             re-run every tool call; exit 1 on a mismatch
    python -m pasarbench.service usage acme [--group-by model|day|conversation]
    python -m pasarbench.service retention acme [DAYS|default]
    python -m pasarbench.service policy acme [preload|preload-named|jit|default]
                                 how its agent is given the policy (v95): shown, or
                                 set for the conversations it opens from then on
                                 how long what its customers say is kept (v89): shown,
                                 or set (default: PASAR_RETENTION_DAYS)
    python -m pasarbench.service erase-customer acme U002  every conversation of hers, and her
                                 world, erased (v91)
    python -m pasarbench.service erase-conversation acme cv_...
    python -m pasarbench.service gc                      conversations past their tenant's
                                 retention erased (v89), and what an erasure left to erase
                                 (v91); expired Idempotency-Keys forgotten
    python -m pasarbench.service nodes                   the processes serving on this database,
                                 which are counted, and the breakers open (v82)
    python -m pasarbench.service profile p.json [--turns N] [--folded p.folded]
                                 what a profile (GET /v1/admin/profile) adds up to

The database is PASAR_DATABASE_URL (config.py); `--database-url` overrides it.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

MIGRATIONS = Path(__file__).parent / "migrations"


def alembic_config(url: str):  # noqa: ANN201 -- alembic is imported here, not at the top
    from alembic.config import Config
    cfg = Config()
    cfg.set_main_option("script_location", str(MIGRATIONS))
    cfg.set_main_option("sqlalchemy.url", url.replace("%", "%%"))
    return cfg


def _sqlite_dir(url: str) -> None:
    """sqlite:///data/pasar.db: make data/ first."""
    if url.startswith("sqlite:///") and not url.startswith("sqlite:///:memory:"):
        Path(url[len("sqlite:///"):]).parent.mkdir(parents=True, exist_ok=True)


def shared_on_sqlite(limits: str, url: str, workers: int) -> bool:
    """`serve --workers N` on one SQLite file with PASAR_LIMITS=auto: N
    processes are a deployment, and their limits are shared -- `auto` keeps
    them a process's own on SQLite for the one process it usually is, never
    to hand N of them N times each (WHAT_FAILED #71)."""
    return workers > 1 and url.startswith("sqlite") and limits == "auto"


def main(argv: list[str] | None = None) -> int:
    from .config import POLICY_MODES, RETENTION_MAX_DAYS, Settings, usd_to_picousd

    ap = argparse.ArgumentParser(prog="python -m pasarbench.service",
                                 description="The PasarBench agent service.")
    ap.add_argument("--database-url", help="default: PASAR_DATABASE_URL")
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("migrate", help="upgrade the schema to the latest revision")
    t = sub.add_parser("create-tenant", help="a tenant, its starting world and its first key")
    t.add_argument("tenant_id")
    t.add_argument("--name", required=True)
    t.add_argument("--world", default="demo", help="demo | task:<task_id> | synthetic:<n>")
    t.add_argument("--daily-budget-usd")
    t.add_argument("--retention-days", type=int, help="default: PASAR_RETENTION_DAYS")
    t.add_argument("--policy-mode", choices=POLICY_MODES, help="default: PASAR_POLICY_MODE")
    k = sub.add_parser("create-key")
    k.add_argument("tenant_id")
    r = sub.add_parser("revoke-key")
    r.add_argument("key_id")
    tk = sub.add_parser("create-token-key", help="a key the tenant's storefront signs its "
                                                  "customers' tokens with (v88)")
    tk.add_argument("tenant_id")
    rt = sub.add_parser("revoke-token-key")
    rt.add_argument("key_id")
    # No abbreviations: "--key pst_..." would be read as --key-id, and the
    # key signed into the token's header and kept in the shell's history.
    ct = sub.add_parser("customer-token", help="a customer's token, signed as her storefront "
                                               "would, with the key in PASAR_TOKEN_KEY",
                        allow_abbrev=False)
    ct.add_argument("--key-id", required=True)
    ct.add_argument("--user", required=True)
    ct.add_argument("--seconds", type=float, default=600)
    ct.add_argument("--model")
    ct.add_argument("--market")
    s = sub.add_parser("serve")
    s.add_argument("--host", default="127.0.0.1")
    s.add_argument("--port", type=int, default=8000)
    # Processes: each its own event loop and threads, every limit shared with
    # the others through the database (PASAR_LIMITS, v82).
    s.add_argument("--workers", type=int, help="default: PASAR_WORKERS, else 1")
    p = sub.add_parser("replay", help="re-run every tool call of a tenant and compare")
    p.add_argument("tenant_id")
    u = sub.add_parser("usage")
    u.add_argument("tenant_id")
    u.add_argument("--group-by", default="model", choices=("model", "day", "conversation"))
    rp = sub.add_parser("retention", help="how long what a tenant's customers say is kept "
                                          "(v89): shown, or set")
    rp.add_argument("tenant_id")
    rp.add_argument("days", nargs="?", help="1 to 3650, or default (PASAR_RETENTION_DAYS)")
    pm = sub.add_parser("policy", help="how a tenant's agent is given the policy (v95): "
                                       "shown, or set")
    pm.add_argument("tenant_id")
    pm.add_argument("mode", nargs="?", choices=(*POLICY_MODES, "default"),
                    help="default: PASAR_POLICY_MODE")
    ec = sub.add_parser("erase-customer", help="every conversation of a customer's, and her "
                                                "world, erased")
    ec.add_argument("tenant_id")
    ec.add_argument("user_id")
    ev = sub.add_parser("erase-conversation", help="a conversation's text, erased")
    ev.add_argument("tenant_id")
    ev.add_argument("conversation_id")
    sub.add_parser("gc", help="erase conversations past their tenant's retention, forget "
                              "expired Idempotency-Keys")
    sub.add_parser("nodes", help="the processes serving on this database, which are counted, "
                                 "and the breakers open (v82)")
    hd = sub.add_parser("helpdesk", help="where a tenant's tickets are delivered (v93): shown, "
                                         "set (a new signing key, shown once) or removed")
    hd.add_argument("tenant_id")
    hd.add_argument("--url", help="http:// or https://; set from now")
    hd.add_argument("--remove", action="store_true", help="its tickets wait for a poller again")
    sub.add_parser("relay", help="send the tickets due to helpdesks now, once (v93): with "
                                 "PASAR_RELAY_SECONDS=0, run it from a scheduler")
    pr = sub.add_parser("profile", help="what a profile (GET /v1/admin/profile) adds up to")
    pr.add_argument("files", nargs="+", help="profiles, as the endpoint answers them (JSON)")
    pr.add_argument("--turns", type=int, help="the turns served while it ran: CPU per turn")
    pr.add_argument("--folded", help="write its stacks here, for a flame graph")
    pr.add_argument("--top", type=int, default=25)
    args = ap.parse_args(argv)

    if args.cmd == "customer-token":
        # The storefront's side: no database, no PASAR_TOKEN_SECRET -- the
        # key it was given, from its environment, never from an argument
        # (a shell's history would keep it).
        from .tokens import KID, customer_token
        import math
        if not KID.fullmatch(args.key_id):
            print("error: --key-id: the key's id, tk_ and 12 hex digits (the key itself "
                  "goes in PASAR_TOKEN_KEY)", file=sys.stderr)
            return 2
        key = os.environ.get("PASAR_TOKEN_KEY", "").strip()
        if not key:
            print("error: set PASAR_TOKEN_KEY to the token key (pst_...)", file=sys.stderr)
            return 2
        if not (math.isfinite(args.seconds) and args.seconds > 0):
            print("error: --seconds: a number of seconds, more than 0", file=sys.stderr)
            return 2
        extra = {k: v for k, v in (("model", args.model), ("market", args.market)) if v}
        print(customer_token(key, args.key_id, args.user, args.seconds, **extra))
        return 0

    if args.cmd == "profile":
        from .profiling import folded, merge, summarize
        profile = merge([json.loads(Path(f).read_text()) for f in args.files])
        print(summarize(profile, args.turns, args.top))
        if args.folded:
            Path(args.folded).write_text(folded(profile))
        return 0

    try:
        settings = Settings.from_env()
    except ValueError as e:                     # a setting that is not one: said in a line
        print(f"error: {e}", file=sys.stderr)
        return 2
    url = args.database_url or settings.database_url
    _sqlite_dir(url)

    if args.cmd == "serve":
        import uvicorn

        from .observability import uvicorn_log_config
        workers = args.workers
        if workers is None:
            raw = os.environ.get("PASAR_WORKERS", "").strip() or "1"
            if not raw.isdigit() or int(raw) < 1:
                print(f"error: PASAR_WORKERS={raw!r}: a number of processes, 1 or more",
                      file=sys.stderr)
                return 2
            workers = int(raw)
        if shared_on_sqlite(settings.limits, url, workers):
            os.environ["PASAR_LIMITS"] = "deployment"
            print(f"note: {workers} processes on one SQLite file share their limits "
                  f"(PASAR_LIMITS=deployment): each request's check is a write transaction",
                  file=sys.stderr)
        os.environ["PASAR_DATABASE_URL"] = url
        uvicorn.run("pasarbench.service.app:create_app", factory=True, host=args.host,
                    port=args.port, workers=workers, log_level="warning",
                    log_config=uvicorn_log_config(), proxy_headers=True,
                    timeout_keep_alive=settings.keep_alive_seconds)
        return 0

    from .store import make_engine, seed_tenant, transaction
    engine = make_engine(url, timeout=settings.db_timeout)
    try:
        if args.cmd == "migrate":
            from alembic import command

            from .costs import seed_prices
            command.upgrade(alembic_config(url), "head")
            with transaction(engine, write=True) as conn:
                added = seed_prices(conn)
            print(f"schema at head; price book: {added} rows added")
        elif args.cmd == "create-tenant":
            from .auth import create_key
            from .erasure import set_retention
            budget = usd_to_picousd(args.daily_budget_usd) if args.daily_budget_usd else None
            if args.retention_days is not None and not (
                    1 <= args.retention_days <= RETENTION_MAX_DAYS):
                print(f"error: --retention-days: 1 to {RETENTION_MAX_DAYS}", file=sys.stderr)
                return 2
            digest = seed_tenant(engine, args.tenant_id, args.name, args.world, budget)
            if args.retention_days is not None:
                set_retention(engine, args.tenant_id, args.retention_days)
            if args.policy_mode is not None:
                from .runtime import set_tenant_policy
                set_tenant_policy(engine, args.tenant_id, args.policy_mode)
            key_id, secret = create_key(engine, args.tenant_id)
            print(f"tenant {args.tenant_id}: world {args.world} ({digest})")
            print(f"API key {key_id} -- shown once, keep it:\n{secret}")
        elif args.cmd == "create-key":
            from .auth import create_key
            key_id, secret = create_key(engine, args.tenant_id)
            print(f"API key {key_id} -- shown once, keep it:\n{secret}")
        elif args.cmd == "revoke-key":
            from .auth import revoke_key
            print("revoked" if revoke_key(engine, args.key_id) else "no live key by that id")
        elif args.cmd == "create-token-key":
            from .tokens import create_token_key
            key_id, key = create_token_key(engine, settings.token_secret, args.tenant_id)
            print(f"token key {key_id} -- shown once, keep it; its storefront signs its "
                  f"customers' tokens with it (HS256, kid {key_id}):\n{key}")
        elif args.cmd == "revoke-token-key":
            from .tokens import revoke_token_key
            print("revoked" if revoke_token_key(engine, args.key_id)
                  else "no live token key by that id")
        elif args.cmd == "replay":
            from .replay import replay_tenant
            report = replay_tenant(engine, args.tenant_id)
            print(json.dumps(report, indent=2))
            return 0 if report["ok"] else 1
        elif args.cmd == "usage":
            from .costs import usage_report
            from .store import deadline
            with deadline(None), transaction(engine, write=False) as conn:   # an operator's
                rows = usage_report(conn, args.tenant_id, args.group_by)
            print(f"{'key':<34} {'calls':>7} {'prompt':>11} {'cached':>11} {'out':>9} "
                  f"{'hit':>6} {'cost':>12}")
            for row in rows:
                print(f"{row['key']:<34} {row['calls']:>7} {row['prompt_tokens']:>11} "
                      f"{row['cached_tokens']:>11} {row['completion_tokens']:>9} "
                      f"{row['cache_hit_rate']:>6.1%} {row['cost_usd']:>12}")
        elif args.cmd == "retention":
            from .erasure import retention, set_retention
            if args.days is None:
                found, days = retention(engine, args.tenant_id)
                if not found:
                    print(f"error: no tenant {args.tenant_id!r}", file=sys.stderr)
                    return 2
                default = settings.retention_days
                print(f"{args.tenant_id}: {days} days" if days is not None else
                      f"{args.tenant_id}: the deployment's -- "
                      + (f"{default} days" if default else "kept until erased"))
                return 0
            if args.days == "default":
                days = None
            elif (args.days.isascii() and args.days.isdigit()
                  and 1 <= int(args.days) <= RETENTION_MAX_DAYS):
                days = int(args.days)
            else:
                print(f"error: days: 1 to {RETENTION_MAX_DAYS}, or default", file=sys.stderr)
                return 2
            if not set_retention(engine, args.tenant_id, days):
                print(f"error: no tenant {args.tenant_id!r}", file=sys.stderr)
                return 2
            print(f"{args.tenant_id}: " + (f"{days} days" if days else "the deployment's")
                  + " -- from the next sweep")
        elif args.cmd == "policy":
            from .runtime import set_tenant_policy, tenant_policy
            if args.mode is None:
                found, mode = tenant_policy(engine, args.tenant_id)
                if not found:
                    print(f"error: no tenant {args.tenant_id!r}", file=sys.stderr)
                    return 2
                print(f"{args.tenant_id}: {mode}" if mode is not None else
                      f"{args.tenant_id}: the deployment's -- {settings.policy_mode}")
                return 0
            mode = None if args.mode == "default" else args.mode
            if not set_tenant_policy(engine, args.tenant_id, mode):
                print(f"error: no tenant {args.tenant_id!r}", file=sys.stderr)
                return 2
            print(f"{args.tenant_id}: " + (mode or f"the deployment's ({settings.policy_mode})")
                  + " -- for the conversations it opens from now on")
        elif args.cmd == "erase-customer":
            from .erasure import erase_customer
            from .store import deadline
            # An operator's: as long as it takes. The API's is bounded by
            # transaction, each a batch of hers (v91); this, not at all.
            with deadline(None):
                done = erase_customer(engine, args.tenant_id, args.user_id)
            cids = done.conversations
            print(f"{len(cids)} conversations erased" + (f": {', '.join(cids)}" if cids else ""))
            print("her world erased" if done.world else "her world was already erased")
        elif args.cmd == "erase-conversation":
            from .erasure import erase_conversation
            from .store import deadline
            with deadline(None):
                erased_now = erase_conversation(engine, args.tenant_id, args.conversation_id)
            print("erased" if erased_now else "already erased")
        elif args.cmd == "gc":
            from .auth import Idempotency
            from .erasure import sweep
            from .store import deadline
            with deadline(None):                # an operator's: as long as it takes
                erased = sweep(engine, settings.retention_days)
            print(f"{erased} conversations erased past their tenant's retention")
            print(f"{Idempotency(engine, settings.idempotency_hours).purge()} expired keys removed")
        elif args.cmd == "helpdesk":
            from . import relay as R
            if args.url and args.remove:
                print("error: --url or --remove, not both", file=sys.stderr)
                return 2
            if args.remove:
                if not R.remove_helpdesk(engine, args.tenant_id):
                    print(f"error: tenant {args.tenant_id!r} has no helpdesk", file=sys.stderr)
                    return 2
                print(f"{args.tenant_id}: no helpdesk -- its tickets wait for a poller")
            elif args.url:
                key_id, key = R.set_helpdesk(engine, settings.relay_secret, args.tenant_id,
                                             args.url)
                print(f"{args.tenant_id}: tickets to {R.shown(args.url)}, signed with key "
                      f"{key_id} -- shown once, give it to the helpdesk:\n{key}")
            else:
                found = R.helpdesk(engine, args.tenant_id)
                if found is None:
                    print(f"error: tenant {args.tenant_id!r} has no helpdesk", file=sys.stderr)
                    return 2
                print(json.dumps(found, indent=2))
        elif args.cmd == "relay":
            from .relay import relay_once
            if not settings.relay_secret:
                print("error: tickets are not relayed here: set PASAR_RELAY_SECRET",
                      file=sys.stderr)
                return 2
            done = relay_once(engine, settings)
            print(json.dumps(dict(sorted(done.items()))))
        elif args.cmd == "nodes":
            from .limits import processes
            rows, opened = processes(engine)
            print(json.dumps({"processes": rows, "breakers_open": opened}, indent=2))
    except Exception as e:  # noqa: BLE001 -- a CLI says what went wrong, in one line
        print(f"error: {type(e).__name__}: {e}", file=sys.stderr)
        return 2
    finally:
        engine.dispose()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
