"""
The service's settings, from PASAR_* environment variables -- never from a
file the service finds by itself. Provider keys are read by the model
registry (models.py), each from its own provider's variables only.

    PASAR_DATABASE_URL            sqlite:///data/pasar.db (local) or
                                  postgresql+psycopg://user:pass@host:5432/db
    PASAR_ADMIN_TOKEN             the operator's token for /v1/admin/*; unset:
                                  those routes answer 404 (use the CLI)
    PASAR_DEFAULT_MODEL           mock
    PASAR_MODELS                  the models tenants may ask for, comma-separated;
                                  "scripted:*" allows every reference solution
    PASAR_MODELS_FILE             a JSON file of more model presets (models.py)
    PASAR_POLICY_MODE             preload (or preload-named, jit); a tenant's own
                                  (PUT /v1/policy, v95) in its place
    PASAR_STRICT_MONEY            1: the platform refuses a refund past what was paid
    PASAR_MAX_STEPS_PER_TURN      16 model calls a turn
    PASAR_MAX_TOOL_CALLS_PER_TURN 24
    PASAR_MAX_TURN_SECONDS        120
    PASAR_MAX_TURNS               40 customer turns a conversation
    PASAR_CONVERSATION_BUDGET_USD 0.50 a conversation, all its model calls
    PASAR_CONVERSATION_MAX_TOKENS 2000000
    PASAR_CONVERSATION_MAX_STEPS  0: model calls a conversation may make in all (0: no cap;
                                  scripts/service_sweep.py sets the benchmark's 30)
    PASAR_PROVIDER_CONCURRENCY    16 calls in flight to one provider: the deployment's,
                                  shared out between its processes (PASAR_LIMITS)
    PASAR_PROVIDER_ACQUIRE_TIMEOUT 30 seconds to wait for one of them
    PASAR_MAX_CONCURRENT_TURNS    256 turns at once, per process; past it, 503. A turn
                                  waiting on its model holds no thread (v81): this
                                  bounds memory and the CPU a burst can ask for
    PASAR_ADMISSION_TIMEOUT       2 seconds a turn waits to be admitted
    PASAR_THREADS                 64 worker threads: a turn's transactions, and every
                                  handler but a turn's
    PASAR_RATE / PASAR_BURST      10 requests a second a tenant, bursts of 40: the
                                  deployment's (PASAR_LIMITS)
    PASAR_CUSTOMER_RATE / PASAR_CUSTOMER_BURST
                                  2 requests a second a customer, on her own token,
                                  bursts of 20 (v90, limits.py): taken before her
                                  tenant's, which a request refused for her does not
                                  touch; 0: none. A burst refills within an hour
    PASAR_CUSTOMER_TURNS_HOUR / PASAR_CUSTOMER_TURNS_BURST
                                  60 turns an hour a customer, on her own token, 5 at
                                  once (v90): counted as a turn takes its lease; 0:
                                  none. The burst is at most the hour's turns
    PASAR_LIMITS                  auto: deployment on PostgreSQL, and on SQLite for
                                  `serve --workers N`; else process.
                                  deployment: the processes that share the database share
                                  the provider limits, the tenants' buckets and the
                                  breakers' openings (limits.py, v82); process: each its
                                  own, as before v82 -- N processes allow N times each.
                                  On SQLite a shared bucket is a write transaction a
                                  request, behind any long write (WHAT_FAILED #71)
    PASAR_HEARTBEAT_SECONDS       5: how often a process says it is serving; one silent for
                                  three heartbeats is not counted
    PASAR_LEASE_SECONDS           60: a turn's hold on its conversation, renewed every
                                  third of it while the turn runs; a dead process's
                                  turn frees its conversation within one
    PASAR_IDEMPOTENCY_HOURS       24
    PASAR_POOL_SIZE / PASAR_MAX_OVERFLOW  10 / 20 database connections
    PASAR_DB_TIMEOUT              10: the longest, in seconds, a request waits on PostgreSQL
                                  (v83) -- a connection lent comes back within it or is
                                  shut down, a statement is ended by the server at 80% of
                                  it, a free connection is waited for as long, a new one
                                  5 s at most; past it the request is answered 503, and
                                  until the database answers again the next are refused
                                  at once, but for one a second (store.Silence)
    PASAR_SLICE_CACHE             2000 customers' slices kept, per process, by the write
                                  each was read at (store.Slices); 0 where another
                                  system writes the world tables
    PASAR_HISTORY_CACHE_MB        64: conversations' messages and actions kept, per
                                  process, as their last turn there left them -- on
                                  PostgreSQL, used while the conversation's counters
                                  say nothing has been written since (v85,
                                  runtime.Histories); 0 keeps none
    PASAR_MOCK_LATENCY_MS         0: the mock model's simulated latency
    PASAR_MOCK_JITTER             0: how far each call's latency strays from it, a
                                  fraction (0.3: anywhere from 70% to 130%), as a
                                  provider's does
    PASAR_KEEP_ALIVE_SECONDS      75: how long `serve` keeps an idle connection open --
                                  longer than a load balancer's usual 60, so that the
                                  balancer closes first (uvicorn's own default, 5,
                                  races a client sending its next request)
    PASAR_TOKEN_SECRET            the deployment's secret customers' token keys are derived
                                  from (v88, tokens.py): 32 characters at least, the same
                                  on every process; unset, customer tokens are refused
    PASAR_TOKEN_MAX_SECONDS       3600: how far ahead a customer token's exp may be
    PASAR_CORS_ORIGINS            the origins whose pages may call the API from a browser,
                                  comma-separated (a storefront's, for its customers'
                                  tokens: v88); unset, none
    PASAR_RETENTION_DAYS          unset: what customers said is kept until it is erased;
                                  N (1 to 3650): a conversation's text is erased N days
                                  after its last turn or its closing, for every tenant
                                  that sets no period of its own (v89, erasure.py); the
                                  same on every process
    PASAR_RETENTION_SWEEP_SECONDS 3600: how often each process looks for conversations past
                                  their tenant's period, and erases them (1 or more);
                                  0: never -- the `gc` command does it (and forgets
                                  expired Idempotency-Keys, which a sweep does not)
    PASAR_RELAY_SECRET            the deployment's secret helpdesks' signing keys are derived
                                  from (v93, relay.py): 32 characters at least, the same on
                                  every process; unset, no helpdesk is set and none relays
    PASAR_RELAY_SECONDS           2: how often each process looks for tickets due to a
                                  helpdesk, and sends them (0: never -- the `relay` command
                                  does)
    PASAR_RELAY_TIMEOUT           10: seconds a send to a helpdesk takes at most, all of it --
                                  its name looked up, connecting, writing, its answer
    PASAR_RELAY_ATTEMPTS          24: how many times a ticket is sent before it is given up
                                  on -- the waits between them 7.7 to 15.4 hours in all
    PASAR_MAX_BODY_BYTES          131072 (128 KiB): the most a request's body may be, refused
                                  413 before it is read (v92; 0: no cap) -- the largest a
                                  request the API takes can be: 8,000 characters each
                                  written as JSON's two escapes (12 bytes), 96,015 bytes
    PASAR_STREAM_COALESCE_MS      0: milliseconds to coalesce provider SSE reads after the
                                  first text delta of a step (0: read every chunk at once;
                                  e.g. 25 cuts event-loop wakeups under high concurrency
                                  without hurting TTFT; max 1000)
    PASAR_LOG_LEVEL               INFO
"""

from __future__ import annotations

import math
import os
import re
from dataclasses import dataclass, field, fields
from decimal import Decimal


TOKEN_SECRET_MIN = 32
MAX_BODY_BYTES = 131_072                   # PASAR_MAX_BODY_BYTES' default (v92, v93)


def _env(name: str, default: str) -> str:
    v = os.environ.get(name)
    return default if v is None or v.strip() == "" else v.strip()


def check_token_secret(secret: str) -> None:
    """PASAR_TOKEN_SECRET, if set, is long enough to derive keys from (v88)."""
    if secret and len(secret) < TOKEN_SECRET_MIN:
        raise ValueError(f"PASAR_TOKEN_SECRET: {TOKEN_SECRET_MIN} characters at least")


def check_relay_secret(secret: str) -> None:
    """PASAR_RELAY_SECRET, if set, is long enough to derive keys from (v93)."""
    if secret and len(secret) < TOKEN_SECRET_MIN:
        raise ValueError(f"PASAR_RELAY_SECRET: {TOKEN_SECRET_MIN} characters at least")


RETENTION_MAX_DAYS = 3650                  # ten years (v89)
FORGET_SECONDS = 3600.0                    # a customer's bucket not written this long (v90)


def retention_days(raw: str) -> int | None:
    """PASAR_RETENTION_DAYS: unset or empty, none (kept until erased); else
    whole days, checked by validate()."""
    raw = raw.strip()
    if not raw:
        return None
    if not re.fullmatch(r"[0-9]{1,9}", raw):
        raise ValueError(f"PASAR_RETENTION_DAYS={raw!r}: a whole number of days, 1 to "
                         f"{RETENTION_MAX_DAYS}, or unset")
    return int(raw)


def usd_to_picousd(usd: str) -> int:
    return int(Decimal(usd) * 10 ** 12)



# How the agent is given the policy (harness/prompts.py): the whole policy in
# its prompt, the same with the tools it describes named, or none of it and
# looked up (search_policy). The deployment's, and since v95 a tenant's own.
POLICY_MODES = ("preload", "preload-named", "jit")

@dataclass
class Settings:
    database_url: str = "sqlite:///data/pasar.db"
    admin_token: str = field(default="", repr=False)
    default_model: str = "mock"
    models: tuple[str, ...] = ("mock", "scripted:*")
    models_file: str = ""
    policy_mode: str = "preload"
    strict_money: bool = True
    max_steps_per_turn: int = 16
    max_tool_calls_per_turn: int = 24
    max_turn_seconds: float = 120.0
    max_turns: int = 40
    conversation_budget_picousd: int = usd_to_picousd("0.50")
    conversation_max_tokens: int = 2_000_000
    conversation_max_steps: int = 0
    provider_concurrency: int = 16
    provider_acquire_timeout: float = 30.0
    max_concurrent_turns: int = 256
    admission_timeout: float = 2.0
    threads: int = 64
    rate: float = 10.0
    burst: int = 40
    customer_rate: float = 2.0
    customer_burst: int = 20
    customer_turns_hour: float = 60.0
    customer_turns_burst: int = 5
    lease_seconds: float = 60.0
    idempotency_hours: float = 24.0
    pool_size: int = 10
    max_overflow: int = 20
    db_timeout: float = 10.0
    slice_cache: int = 2000
    history_cache_mb: int = 64
    limits: str = "auto"
    heartbeat_seconds: float = 5.0
    mock_latency_ms: int = 0
    mock_jitter: float = 0.0
    keep_alive_seconds: float = 75.0
    token_secret: str = field(default="", repr=False)
    token_max_seconds: float = 3600.0
    cors_origins: tuple[str, ...] = ()
    retention_days: int | None = None
    retention_sweep_seconds: float = 3600.0
    relay_secret: str = field(default="", repr=False)
    relay_seconds: float = 2.0
    relay_timeout: float = 10.0
    relay_attempts: int = 24
    max_body_bytes: int = MAX_BODY_BYTES
    stream_coalesce_ms: int = 0
    log_level: str = "INFO"
    extra: dict[str, str] = field(default_factory=dict)

    @classmethod
    def from_env(cls) -> "Settings":
        s = cls(
            database_url=_env("PASAR_DATABASE_URL", cls.database_url),
            admin_token=_env("PASAR_ADMIN_TOKEN", ""),
            default_model=_env("PASAR_DEFAULT_MODEL", cls.default_model),
            models=tuple(m.strip() for m in _env("PASAR_MODELS", "mock,scripted:*").split(",")
                         if m.strip()),
            models_file=_env("PASAR_MODELS_FILE", ""),
            policy_mode=_env("PASAR_POLICY_MODE", cls.policy_mode),
            strict_money=_env("PASAR_STRICT_MONEY", "1") not in ("0", "false", "no"),
            max_steps_per_turn=int(_env("PASAR_MAX_STEPS_PER_TURN", "16")),
            max_tool_calls_per_turn=int(_env("PASAR_MAX_TOOL_CALLS_PER_TURN", "24")),
            max_turn_seconds=float(_env("PASAR_MAX_TURN_SECONDS", "120")),
            max_turns=int(_env("PASAR_MAX_TURNS", "40")),
            conversation_budget_picousd=usd_to_picousd(_env("PASAR_CONVERSATION_BUDGET_USD",
                                                            "0.50")),
            conversation_max_tokens=int(_env("PASAR_CONVERSATION_MAX_TOKENS", "2000000")),
            conversation_max_steps=int(_env("PASAR_CONVERSATION_MAX_STEPS", "0")),
            provider_concurrency=int(_env("PASAR_PROVIDER_CONCURRENCY", "16")),
            provider_acquire_timeout=float(_env("PASAR_PROVIDER_ACQUIRE_TIMEOUT", "30")),
            max_concurrent_turns=int(_env("PASAR_MAX_CONCURRENT_TURNS", "256")),
            admission_timeout=float(_env("PASAR_ADMISSION_TIMEOUT", "2")),
            threads=int(_env("PASAR_THREADS", "64")),
            rate=float(_env("PASAR_RATE", "10")),
            burst=int(_env("PASAR_BURST", "40")),
            customer_rate=float(_env("PASAR_CUSTOMER_RATE", "2")),
            customer_burst=int(_env("PASAR_CUSTOMER_BURST", "20")),
            customer_turns_hour=float(_env("PASAR_CUSTOMER_TURNS_HOUR", "60")),
            customer_turns_burst=int(_env("PASAR_CUSTOMER_TURNS_BURST", "5")),
            lease_seconds=float(_env("PASAR_LEASE_SECONDS", "60")),
            idempotency_hours=float(_env("PASAR_IDEMPOTENCY_HOURS", "24")),
            pool_size=int(_env("PASAR_POOL_SIZE", "10")),
            max_overflow=int(_env("PASAR_MAX_OVERFLOW", "20")),
            db_timeout=float(_env("PASAR_DB_TIMEOUT", "10")),
            slice_cache=int(_env("PASAR_SLICE_CACHE", "2000")),
            history_cache_mb=int(_env("PASAR_HISTORY_CACHE_MB", "64")),
            limits=_env("PASAR_LIMITS", "auto").lower(),
            heartbeat_seconds=float(_env("PASAR_HEARTBEAT_SECONDS", "5")),
            mock_latency_ms=int(_env("PASAR_MOCK_LATENCY_MS", "0")),
            mock_jitter=float(_env("PASAR_MOCK_JITTER", "0")),
            keep_alive_seconds=float(_env("PASAR_KEEP_ALIVE_SECONDS", "75")),
            token_secret=_env("PASAR_TOKEN_SECRET", ""),
            token_max_seconds=float(_env("PASAR_TOKEN_MAX_SECONDS", "3600")),
            cors_origins=tuple(o.strip() for o in _env("PASAR_CORS_ORIGINS", "").split(",")
                               if o.strip()),
            retention_days=retention_days(_env("PASAR_RETENTION_DAYS", "")),
            retention_sweep_seconds=float(_env("PASAR_RETENTION_SWEEP_SECONDS", "3600")),
            relay_secret=_env("PASAR_RELAY_SECRET", ""),
            relay_seconds=float(_env("PASAR_RELAY_SECONDS", "2")),
            relay_timeout=float(_env("PASAR_RELAY_TIMEOUT", "10")),
            relay_attempts=int(_env("PASAR_RELAY_ATTEMPTS", "24")),
            max_body_bytes=int(_env("PASAR_MAX_BODY_BYTES", str(MAX_BODY_BYTES))),
            stream_coalesce_ms=int(_env("PASAR_STREAM_COALESCE_MS", "0")),
            log_level=_env("PASAR_LOG_LEVEL", "INFO").upper(),
        )
        s.validate()
        return s

    def validate(self) -> None:
        if self.policy_mode not in POLICY_MODES:
            raise ValueError(f"PASAR_POLICY_MODE {self.policy_mode!r}: preload, jit or "
                             f"preload-named")
        if self.max_concurrent_turns < 1 or self.threads < 1:
            raise ValueError("PASAR_MAX_CONCURRENT_TURNS and PASAR_THREADS are at least 1")
        if self.limits not in ("auto", "deployment", "process"):
            raise ValueError(f"PASAR_LIMITS {self.limits!r}: auto, deployment or process")
        if self.heartbeat_seconds <= 0:
            raise ValueError("PASAR_HEARTBEAT_SECONDS is more than 0")
        if self.db_timeout < 1:
            raise ValueError("PASAR_DB_TIMEOUT is 1 second or more")
        check_token_secret(self.token_secret)
        if not (math.isfinite(self.token_max_seconds) and self.token_max_seconds > 0):
            raise ValueError("PASAR_TOKEN_MAX_SECONDS is a number of seconds, more than 0")
        for origin in self.cors_origins:
            # As a browser sends it: a scheme and a host, a port perhaps, and
            # nothing after -- "https://shop.example/" would never match.
            if not re.fullmatch(r"https?://[^/\s*]+", origin):
                raise ValueError(f"PASAR_CORS_ORIGINS: {origin!r} is not an origin "
                                 f"(https://host[:port], no path, not *)")
        if self.retention_days is not None and not (
                1 <= self.retention_days <= RETENTION_MAX_DAYS):
            raise ValueError(f"PASAR_RETENTION_DAYS: a whole number of days, 1 to "
                             f"{RETENTION_MAX_DAYS}, or unset")
        if not (self.retention_sweep_seconds == 0 or 1 <= self.retention_sweep_seconds
                < math.inf):
            # Less than a second, and a sweep would follow a sweep: each a
            # look through every tenant's conversations.
            raise ValueError("PASAR_RETENTION_SWEEP_SECONDS: seconds between sweeps, 1 or more "
                             "(0: no sweep)")
        # A customer's buckets refill within FORGET_SECONDS, so that one not
        # written for that long is forgotten (limits.py) as it would stand:
        # empty -- one that refilled slower would be forgotten still holding.
        if not (math.isfinite(self.customer_rate) and (
                self.customer_rate == 0 or self.customer_burst >= 1 and
                self.customer_burst <= self.customer_rate * FORGET_SECONDS)):
            raise ValueError("PASAR_CUSTOMER_RATE / PASAR_CUSTOMER_BURST: a rate (0: none), "
                             "and a burst of 1 or more that the rate refills within an hour")
        if not (math.isfinite(self.customer_turns_hour) and (
                self.customer_turns_hour == 0 or
                1 <= self.customer_turns_burst <= self.customer_turns_hour)):
            raise ValueError("PASAR_CUSTOMER_TURNS_HOUR / PASAR_CUSTOMER_TURNS_BURST: turns an "
                             "hour (0: none), and a burst of 1 to as many")
        check_relay_secret(self.relay_secret)
        if not (self.relay_seconds == 0 or 0.1 <= self.relay_seconds < math.inf):
            raise ValueError("PASAR_RELAY_SECONDS: seconds between a process's looks for "
                             "tickets due, 0.1 or more (0: none)")
        if not (math.isfinite(self.relay_timeout) and 0.1 <= self.relay_timeout <= 300):
            raise ValueError("PASAR_RELAY_TIMEOUT: seconds, 0.1 to 300")
        if not (1 <= self.relay_attempts <= 1000):
            raise ValueError("PASAR_RELAY_ATTEMPTS: 1 to 1000")
        if not (0 <= self.stream_coalesce_ms <= 1000):
            raise ValueError("PASAR_STREAM_COALESCE_MS: whole milliseconds, 0 to 1000")
        for f in fields(self):
            v = getattr(self, f.name)
            if isinstance(v, (int, float)) and not isinstance(v, bool) and v < 0:
                raise ValueError(f"{f.name} is negative")

    def public(self) -> dict[str, object]:
        """What /v1/admin/settings may show: everything but the token."""
        return {f.name: getattr(self, f.name) for f in fields(self)
                if f.name not in ("admin_token", "token_secret", "relay_secret", "extra")}
