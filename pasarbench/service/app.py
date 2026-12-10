"""
The HTTP API (FastAPI): what a storefront's backend calls to give its
customers the agent.

    POST /v1/conversations                     open one, for a customer (Idempotency-Key)
    POST /v1/conversations/{id}/messages       the customer's message; the agent's reply,
                                               or ?stream=true for Server-Sent Events as the
                                               turn runs (Idempotency-Key)
    GET  /v1/conversations[/{id}[/messages|/events|/tool-calls]]
    POST /v1/conversations/{id}/close
    POST /v1/conversations/{id}/erase          what was said in it, erased (v89)
    POST /v1/customers/{user_id}/erase         every conversation of hers, erased (v89), and
                                               her world (v91)
    GET|PUT /v1/retention                      how long what customers said is kept (v89)
    GET|PUT /v1/policy                         how its agent is given the policy (v95)
    GET  /v1/usage                             the ledger, by model, day or conversation
    /v1/admin/...                              tenants, keys, replay, the outbox and where a
                                               tenant's tickets are delivered (v93), a profile
                                               of the process (operator token)
    GET  /healthz /readyz /metrics /docs /openapi.json

Who calls: the tenant's API key (its backend: every customer's conversations),
or a customer's own token, which the storefront signs for her (v88,
tokens.py): her conversations alone, opened with what the storefront chose.

Every error is application/problem+json (errors.py) with its own type; 429
and 503 carry Retry-After. Every request carries X-Request-ID back, and logs
one JSON line (observability.py). A turn is a coroutine (v81): it holds one of
the PASAR_THREADS worker threads only while one of its transactions runs,
none while it waits on its model, and at most PASAR_MAX_CONCURRENT_TURNS
turns run at once -- past that the service answers 503 rather than queueing
without bound. Every other handler is synchronous, in the same pool.

(No `from __future__ import annotations` here: FastAPI reads the handlers'
annotations at runtime, and the dependencies they name live in create_app.)
"""

import asyncio
import hmac
import json
import logging
import re
import time
import uuid
from collections import deque
from contextlib import asynccontextmanager
from datetime import datetime, timezone
from decimal import InvalidOperation
from typing import Annotated, Any, AsyncIterator, Literal

import anyio
import anyio.to_thread
from fastapi import Depends, FastAPI, Header, Path, Query, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse, Response, StreamingResponse
from prometheus_client import CONTENT_TYPE_LATEST, generate_latest
from pydantic import AfterValidator, BaseModel, Field
from sqlalchemy import Engine, inspect, select, text, update
from starlette.exceptions import HTTPException as StarletteHTTPException

from . import __version__
from . import erasure
from . import errors as E
from . import relay as R
from . import schema as S
from .auth import Idempotency, KeyCache, create_key, request_hash, revoke_key
from .config import POLICY_MODES, RETENTION_MAX_DAYS, Settings, usd_to_picousd
from .costs import seed_prices, usage_report
from .limits import Deployment, LocalRate, customer_bucket, reserve
from .observability import Metrics, configure_logging, watch_loop
from .profiling import MAX_SECONDS, Busy, Sampler, running
from .replay import replay_tenant
from .resilience import TenantLimits
from .runtime import (LeaseLost, Runtime, Turn, iso, set_tenant_policy, tenant_policy,
                      utcnow)
from .tokens import Caller, Tokens, create_token_key, revoke_token_key
from .store import (SQLITE_BUSY_SECONDS, DatabaseSilent, deadline, is_sqlite, make_engine,
                    seed_tenant, slices, transaction, unavailable)

log = logging.getLogger("pasar.http")
PROBLEM = "application/problem+json"
REQUEST_ID = re.compile(r"^[A-Za-z0-9._-]{1,64}$")
TENANT_ID = r"^[a-z0-9][a-z0-9-]{1,62}$"
CONVERSATION_ID = r"^cv_[0-9a-f]{24}$"
KEY_ID = r"^key_[0-9a-f]{12}$"
TOKEN_KEY_ID = r"^tk_[0-9a-f]{12}$"
CUSTOMER_KEY_MAX = 128                  # characters of a customer's Idempotency-Key (v88)
CONTROL = re.compile(r"[\x00-\x1f\x7f]")
CUSTOMERS = "\x1e"                       # what a customer's Idempotency-Key is kept under
NAME = r"^[^\x00-\x1f]{1,64}$"          # an id a storefront names: no control characters
READY_SECONDS = 2.0                     # /readyz answers within it (v83)
DELTA_SECONDS = 0.05                    # a stream's model.delta frames at most this often (v87)
# What JSON may hold raw but a reader that splits lines as str.splitlines does
# (httpx's iter_lines, say) would cut a frame at: escaped in what is sent (v87).
SEPARATORS = {0x2028: "\\u2028", 0x2029: "\\u2029", 0x85: "\\u0085"}


def _no_nul(v: str) -> str:
    """PostgreSQL's text holds no NUL character: refused here, as invalid
    input, instead of failing deep in a transaction."""
    if "\x00" in v:
        raise ValueError("must not contain a NUL character")
    return v


Text = Annotated[str, AfterValidator(_no_nul)]
Cid = Annotated[str, Path(pattern=CONVERSATION_ID)]
# A retention period: whole days, a JSON integer (not "30", 30.5 or true).
Days = Annotated[int, Field(strict=True, ge=1, le=RETENTION_MAX_DAYS)]

# What a customer's token is not shown (v88, the review): a failed provider's
# own words -- they name its endpoint, and may quote what it was sent -- and
# where her conversation's model is served from. The storefront's key reads
# both, as before.
NOT_HERS = ("base_url", "extra_body")
PROVIDER_FAILED = "the model's provider did not answer; the storefront reads why"


def to_her(who: Caller | None, data: dict[str, Any]) -> dict[str, Any]:
    """A turn's result, or a model.error's data, as a customer's token is
    told it."""
    if who is None or who.user_id is None or not data.get("error"):
        return data
    return {**data, "error": PROVIDER_FAILED}


def event_to_her(who: Caller | None, ev: dict[str, Any]) -> dict[str, Any]:
    if who is None or who.user_id is None or ev["type"] not in ("model.error",
                                                                "turn.completed"):
        return ev
    return {**ev, "data": to_her(who, ev["data"])}


def conversation_to_her(who: Caller | None, out: dict[str, Any]) -> dict[str, Any]:
    if who is None or who.user_id is None:
        return out
    p = out["provenance"]
    return {**out, "provenance": {**p, "model_settings": {
        k: v for k, v in p["model_settings"].items() if k not in NOT_HERS}}}


# ---------------------------------------------------------------------------
# Request and response bodies (the OpenAPI document is built from these)
# ---------------------------------------------------------------------------

class Problem(BaseModel):
    type: str
    title: str
    status: int
    detail: str
    instance: str | None = None


class OpenConversation(BaseModel):
    user_id: str | None = Field(None, pattern=NAME, description="the customer, as the "
                                "storefront knows her -- required with an API key; with her "
                                "own token, hers or left out. Her identity is still verified "
                                "in the conversation, by the agent, as the policy says")
    model: Text | None = Field(None, max_length=200,
                               description="default: PASAR_DEFAULT_MODEL; with a customer's "
                               "token, the token's model or the default, which the body may "
                               "only repeat")
    market: str | None = Field(None, pattern=r"^[A-Z]{2}$",
                               description="the market she is shopping in, which the agent "
                               "is told: SG, MY, ID, TH, VN or PH (default: her country); "
                               "with a customer's token, the token's, which the body may "
                               "only repeat")


class CustomerMessage(BaseModel):
    content: Text = Field(min_length=1, max_length=8000)


class Usage(BaseModel):
    prompt_tokens: int
    cached_tokens: int
    completion_tokens: int


class TurnUsage(Usage):
    model_calls: int


class Provenance(BaseModel):
    prompt_digest: str
    policy_digest: str
    tools_digest: str
    tool_checks: int
    strict_money: bool
    world_clock: str
    model_settings: dict[str, Any]


class Conversation(BaseModel):
    conversation_id: str
    user_id: str
    market: str
    status: str
    model: str
    policy_mode: str
    provenance: Provenance
    identity_verified: bool
    turns: int
    model_calls: int
    tool_calls: int
    usage: Usage
    cost_picousd: int
    cost_usd: str
    last_stop: str | None
    turn_in_progress: bool
    created_at: str | None
    updated_at: str | None
    closed_at: str | None
    erased_at: str | None = Field(None, description="when what was said in it was erased "
                                  "(v89): its messages, events and tool calls' arguments")


class ConversationPage(BaseModel):
    data: list[Conversation]
    next: str | None = Field(description="pass as `before` for the next page; null at the end")


class ToolCallSummary(BaseModel):
    tool: str
    args: Any
    ok: bool | None
    error: str | None


class TurnResult(BaseModel):
    conversation_id: str
    turn: int
    reply: str
    fallback: bool = Field(description="the agent could not finish, and the platform replied")
    stop_reason: str = Field(description="replied | max_steps | max_turn_seconds | "
                             "conversation_budget | tenant_budget | provider_unavailable | "
                             "provider_error")
    tool_calls: list[ToolCallSummary]
    usage: TurnUsage
    cost_picousd: int
    cost_usd: str
    latency_ms: int
    error: str | None = None


class TranscriptMessage(BaseModel):
    seq: int
    turn: int
    role: str
    content: str
    tool_calls: list[dict[str, Any]] | None = None
    tool_call_id: str | None = None
    name: str | None = None
    platform: bool | None = None


class Event(BaseModel):
    id: int
    type: str
    turn: int
    data: dict[str, Any]
    at: str | None = None


class AuditedToolCall(BaseModel):
    seq: int
    turn: int
    step: int
    tool: str = Field(description="the tool's name; a name the model made up, for a call "
                      "that reached no tool, reads 'unknown' once its conversation is "
                      "erased (v89)")
    args: Any = Field(description="null once its conversation is erased (v89)")
    ok: bool
    error: str | None
    is_write: bool
    dispatched: bool
    world_seq: int | None
    customer_seq: int | None
    allocated_ids: list[str] | None
    attempts: int
    latency_ms: int


class UsageRow(BaseModel):
    key: str
    calls: int
    prompt_tokens: int
    cached_tokens: int
    completion_tokens: int
    cache_hit_rate: float
    cost_picousd: int
    cost_usd: str


# How the agent is given the policy (config.POLICY_MODES; v95).
PolicyMode = Literal[POLICY_MODES]


class NewTenant(BaseModel):
    tenant_id: str = Field(pattern=TENANT_ID)
    name: Text = Field(min_length=1, max_length=200)
    world: Text = Field("demo", max_length=100,
                        description="demo | task:<task_id> | synthetic:<n>")
    daily_budget_usd: Text | None = Field(None, max_length=32,
                                          description="a decimal string, e.g. \"25.00\"")
    retention_days: Days | None = Field(None, description="how long what its customers say "
                                        "is kept, in days from a conversation's last turn "
                                        "or closing (v89); default: the deployment's "
                                        "PASAR_RETENTION_DAYS")
    policy_mode: PolicyMode | None = Field(None, description="how its agent is given the "
                                           "policy (v95); default: the deployment's "
                                           "PASAR_POLICY_MODE")


class TenantCreated(BaseModel):
    tenant_id: str
    world: str
    world_digest: str
    key_id: str
    api_key: str = Field(description="shown once; only its SHA-256 is kept")


class KeyCreated(BaseModel):
    key_id: str
    api_key: str


class TokenKeyCreated(BaseModel):
    key_id: str
    token_key: str = Field(description="shown once, and kept nowhere: the storefront signs "
                           "its customers' tokens with it (HS256, kid: key_id)")


class CustomerErased(BaseModel):
    user_id: str
    erased: list[str] = Field(description="her conversations erased now -- closed now, or "
                              "their text erased now after a request before was cut off -- "
                              "none if every one of hers already was")
    world: bool = Field(description="whether her world was erased now (v91): false if an "
                        "erasure before had and nothing of hers was written since")


class Retention(BaseModel):
    days: int | None = Field(description="the tenant's own period, in days from a "
                             "conversation's last turn or closing; null: the deployment's")
    deployment_days: int | None = Field(description="PASAR_RETENTION_DAYS; null: none")
    effective_days: int | None = Field(description="what the next sweep applies; null: what "
                                       "customers said is kept until it is erased")
    sweep_seconds: float = Field(description="how often a process sweeps (each its own); 0: "
                                 "the operator's `gc` command does")


class SetRetention(BaseModel):
    days: Days | None = Field(description="1 to 3650; null: the deployment's period")


class Policy(BaseModel):
    policy_mode: str | None = Field(description="the tenant's own; null: the deployment's")
    deployment_mode: str = Field(description="PASAR_POLICY_MODE")
    effective_mode: str = Field(description="what a conversation opened now is given")


class SetPolicy(BaseModel):
    policy_mode: PolicyMode | None = Field(
        description="preload: the whole policy in the agent's prompt; preload-named: the "
                    "same, with the tools it describes named; jit: none of it, looked up "
                    "with search_policy (no run of the benchmark has measured it); null: "
                    "the deployment's")


class OutboxAck(BaseModel):
    event_ids: list[int] = Field(max_length=1000)


class SetHelpdesk(BaseModel):
    url: Text = Field(min_length=1, max_length=R.URL_LENGTH,
                      description="where the tenant's tickets are POSTed: http:// or https://, "
                      "a host; shown again as its origin alone")


class HelpdeskSet(BaseModel):
    tenant_id: str
    url: str = Field(description="its origin: what the API shows of it again")
    key_id: str
    signing_key: str = Field(description="shown once, and kept nowhere: the helpdesk checks "
                             "each delivery's Pasar-Signature with it (relay.verify)")


class Helpdesk(BaseModel):
    tenant_id: str
    url: str = Field(description="its origin")
    key_id: str
    created_at: str | None
    waiting: int = Field(description="its tickets not yet delivered, nor given up on")
    failed: int = Field(description="its tickets given up on: POST /v1/admin/outbox/retry")
    failures: int = Field(description="its sends that failed in a row")
    paused_until: str | None = Field(description="none is sent it before then")


ERRORS: dict[int | str, dict[str, Any]] = {
    code: {"model": Problem, "content": {PROBLEM: {}}}
    for code in (400, 401, 404, 409, 413, 422, 429, 503)}
# A route a customer's token reaches, or is refused (v88).
TOKEN_ERRORS = {**ERRORS, 403: {"model": Problem, "content": {PROBLEM: {}}}}


class _BodyTooLarge(Exception):
    """Sentinel raised when a streamed request body crosses PASAR_MAX_BODY_BYTES."""


class RequestGuard:
    """Pre-authentication and request-body size cap before FastAPI reads or
    parses the body (v92; docs/SERVICE.md, "A body bounded before it is read").

    1. On /v1/* routes (except CORS OPTIONS preflight), checks Authorization
       before calling `receive()` so an unauthenticated megabyte payload is
       refused at header cost (401, or 404 when the admin API is off).
       Verified callers are stashed on `scope["state"]["preauth_caller"]` so
       `caller()` does no second lookup.
    2. Enforces `PASAR_MAX_BODY_BYTES` on both declared Content-Length (zero
       body bytes read) and chunked streams (aborts the instant cumulative
       bytes cross the cap), answering RFC 9457 413 Payload Too Large."""

    def __init__(self, app: Any, *, settings: Settings, keys: KeyCache,
                 tokens: Tokens, metrics: Metrics, database_down: Any) -> None:
        self.app = app
        self.settings = settings
        self.keys = keys
        self.tokens = tokens
        self.metrics = metrics
        self.database_down = database_down

    @staticmethod
    async def _send_problem(scope: dict, receive: Any, send: Any, path: str,
                            err: E.ServiceError) -> None:
        res = JSONResponse(err.problem(instance=path), status_code=err.status,
                           media_type=PROBLEM, headers=err.headers())
        await res(scope, receive, send)

    async def __call__(self, scope: dict, receive: Any, send: Any) -> None:
        if scope["type"] != "http":
            await self.app(scope, receive, send)
            return
        path = scope.get("path", "")
        method = scope.get("method", "").upper()
        auth_raw: bytes | None = None
        cl_raw: bytes | None = None
        for k, v in scope.get("headers", ()):
            lk = k.lower()
            if lk == b"authorization" and auth_raw is None:
                auth_raw = v
            elif lk == b"content-length" and cl_raw is None:
                cl_raw = v

        # 1. Pre-auth on /v1/* before reading a single byte of the body.
        if path.startswith("/v1/") and method != "OPTIONS":
            auth = auth_raw.decode("latin-1") if auth_raw else ""
            if path == "/v1/admin" or path.startswith("/v1/admin/"):
                token = self.settings.admin_token
                if not token:
                    await self._send_problem(
                        scope, receive, send, path,
                        E.NotFound("the admin API is off: set PASAR_ADMIN_TOKEN, or use the CLI"))
                    return
                given = auth[7:].strip() if auth.startswith("Bearer ") else ""
                if not hmac.compare_digest(given.encode(), token.encode()):
                    await self._send_problem(
                        scope, receive, send, path,
                        E.Unauthorized("the operator's token is needed here"))
                    return
            else:
                if not auth or not auth.startswith("Bearer "):
                    await self._send_problem(
                        scope, receive, send, path,
                        E.Unauthorized("send Authorization: Bearer <API key or customer token>"))
                    return
                given = auth[7:].strip()
                try:
                    if given.count(".") == 2:
                        who = await anyio.to_thread.run_sync(self.tokens.verify, given)
                    else:
                        hit, found = self.keys.peek(given)
                        if not hit:
                            found = await anyio.to_thread.run_sync(self.keys.lookup, given)
                        if found is None:
                            raise E.Unauthorized()
                        who = Caller(found[0], key_id=found[1])
                except E.ServiceError as err:
                    await self._send_problem(scope, receive, send, path, err)
                    return
                except Exception as err:  # noqa: BLE001 -- preserve 503/500 handler semantics
                    if unavailable(err):
                        await self._send_problem(scope, receive, send, path,
                                                 self.database_down(err))
                        return
                    log.error("unhandled", exc_info=err,
                              extra={"request_id": scope.get("state", {}).get("request_id")})
                    await self._send_problem(
                        scope, receive, send, path,
                        E.ServiceError("an unexpected error; it has been logged"))
                    return
                state = scope.setdefault("state", {})
                state["preauth_caller"] = who
                state["tenant_id"], state["key_id"], state["user_id"] = (
                    who.tenant_id, who.key_id, who.user_id)

        # 2. Body size cap (declared Content-Length + streaming chunked guard).
        limit = self.settings.max_body_bytes
        if limit <= 0:
            await self.app(scope, receive, send)
            return
        if cl_raw is not None:
            cl_text = cl_raw.decode("latin-1").strip()
            if not (cl_text.isascii() and cl_text.isdigit()):
                await self._send_problem(
                    scope, receive, send, path,
                    E.BadRequest("Content-Length must be a non-negative integer"))
                return
            if int(cl_text) > limit:
                self.metrics.rejections.labels("payload_too_large").inc()
                await self._send_problem(
                    scope, receive, send, path,
                    E.PayloadTooLarge(f"request body exceeds {limit} bytes"))
                return

        seen = 0
        too_large = False
        started = False

        async def guarded_receive() -> dict:
            nonlocal seen, too_large
            msg = await receive()
            if msg["type"] == "http.request":
                seen += len(msg.get("body", b""))
                if seen > limit:
                    too_large = True
                    raise _BodyTooLarge()
            return msg

        async def guarded_send(message: dict) -> None:
            nonlocal started
            if too_large and not started:
                # FastAPI wraps any exception raised during request.body() into
                # HTTPException(400); suppress that so we emit RFC 9457 413.
                return
            if message["type"] == "http.response.start":
                started = True
            await send(message)

        try:
            await self.app(scope, guarded_receive, guarded_send)
        except _BodyTooLarge:
            pass
        if too_large and not started:
            self.metrics.rejections.labels("payload_too_large").inc()
            await self._send_problem(
                scope, receive, send, path,
                E.PayloadTooLarge(f"request body exceeds {limit} bytes"))


# ---------------------------------------------------------------------------
# Middleware: request id, access log, metrics -- plain ASGI, so a streamed
# response streams through it
# ---------------------------------------------------------------------------

class Observe:
    def __init__(self, app: Any, metrics: Metrics):
        self.app, self.metrics = app, metrics

    async def __call__(self, scope: dict, receive: Any, send: Any) -> None:
        if scope["type"] != "http":
            await self.app(scope, receive, send)
            return
        rid = next((v.decode() for k, v in scope.get("headers", [])
                    if k == b"x-request-id"), "")
        if not REQUEST_ID.match(rid):
            rid = uuid.uuid4().hex
        scope.setdefault("state", {})["request_id"] = rid
        status = [500]
        t0 = time.monotonic()

        async def send_with_id(message: dict) -> None:
            if message["type"] == "http.response.start":
                status[0] = message["status"]
                message.setdefault("headers", [])
                message["headers"] = list(message["headers"]) + [(b"x-request-id", rid.encode())]
            await send(message)

        try:
            await self.app(scope, receive, send_with_id)
        finally:
            seconds = time.monotonic() - t0
            route = getattr(scope.get("route"), "path", "unmatched")
            method = scope["method"]
            self.metrics.http_requests.labels(method, route, str(status[0])).inc()
            self.metrics.http_seconds.labels(method, route).observe(seconds)
            log.info("request", extra={"request_id": rid, "method": method, "route": route,
                                       "status": status[0], "ms": int(seconds * 1000),
                                       "tenant_id": scope["state"].get("tenant_id"),
                                       # whose key or token it was (v88): a key leaked,
                                       # or one customer spending the tenant's rate
                                       "key_id": scope["state"].get("key_id"),
                                       "user_id": scope["state"].get("user_id")})


def sent(model: type[BaseModel], out: dict[str, Any]) -> dict[str, Any]:
    """A response body as its model writes it -- every field, defaults
    included -- rendered once (JSONResponse), and those bytes are what an
    Idempotency-Key keeps."""
    return model.model_validate(out).model_dump(mode="json")


def problem_response(err: E.ServiceError, request: Request) -> JSONResponse:
    return JSONResponse(err.problem(instance=request.url.path), status_code=err.status,
                        media_type=PROBLEM, headers=err.headers())


# ---------------------------------------------------------------------------
# The app
# ---------------------------------------------------------------------------

def create_app(settings: Settings | None = None, engine: Engine | None = None) -> FastAPI:
    settings = settings or Settings.from_env()
    configure_logging(settings.log_level)
    if engine is None:
        engine = make_engine(settings.database_url, pool_size=settings.pool_size,
                             max_overflow=settings.max_overflow, timeout=settings.db_timeout)
    slices(engine).size = settings.slice_cache
    metrics = Metrics()
    runtime = Runtime(engine, settings, metrics=metrics)
    # The provider limits, the tenants' buckets and the breakers' openings:
    # the deployment's, shared through the database (v82), or this process's
    # -- by default on SQLite, one machine's file, where a request's check
    # would wait on its one write lock (WHAT_FAILED #71).
    shared = settings.limits == "deployment" or (settings.limits == "auto"
                                                 and not is_sqlite(engine))
    deployment = Deployment(engine, settings, runtime.gates, metrics) if shared else None
    limits = deployment.rate if deployment else LocalRate(
        settings.rate, settings.burst, settings.customer_rate, settings.customer_burst)
    # A customer's turns, on her own token (v90): taken as a turn takes its
    # lease (runtime.py) -- the deployment's bucket, or this process's.
    hour = settings.customer_turns_hour
    runtime.turns = (deployment.turns if deployment else TenantLimits(
        hour / 3600.0, settings.customer_turns_burst)) if hour > 0 else None
    keys = KeyCache(engine)
    tokens = Tokens(engine, settings.token_secret, settings.token_max_seconds,
                    refused=lambda why: metrics.tokens_refused.labels(why).inc())
    idem = Idempotency(engine, settings.idempotency_hours, settings.lease_seconds)
    # /readyz's own connection (v83): one, apart from the pool's.
    ready = None if is_sqlite(engine) else make_engine(
        engine.url.render_as_string(hide_password=False), pool_size=1, max_overflow=0,
        timeout=READY_SECONDS)
    streams: set[asyncio.Task] = set()          # streamed turns, each a task of its own

    @asynccontextmanager
    async def lifespan(_app: FastAPI) -> AsyncIterator[None]:
        anyio.to_thread.current_default_thread_limiter().total_tokens = settings.threads
        try:
            with transaction(engine, write=True) as conn:
                added = seed_prices(conn)
            if added:
                log.info(f"price book: {added} rows added")
        except Exception:  # noqa: BLE001 -- not migrated yet: /readyz says so
            log.warning("price book not seeded: is the database migrated?")
        if deployment is not None:
            await anyio.to_thread.run_sync(deployment.start)
        sweeper = erasure.Sweeper(engine, settings, runtime.histories.erased, metrics).start() \
            if settings.retention_sweep_seconds > 0 else None
        # Tickets to helpdesks (v93): every process relays, with the secret
        # their keys are derived from.
        relaying = R.Relay(engine, settings, metrics).start() \
            if settings.relay_seconds > 0 and settings.relay_secret else None
        app.state.relay = relaying
        lag = asyncio.get_running_loop().create_task(watch_loop(metrics))
        yield
        lag.cancel()
        if relaying is not None:
            await anyio.to_thread.run_sync(relaying.stop)
        if sweeper is not None:
            await anyio.to_thread.run_sync(sweeper.stop)
        # A streamed turn whose client has gone runs on as a task: finished
        # before the process goes, as long as a turn may run.
        if streams:
            await asyncio.wait(set(streams), timeout=settings.max_turn_seconds)
        if deployment is not None:
            await anyio.to_thread.run_sync(deployment.stop)
        await runtime.registry.transport.aclose()
        if ready is not None:
            ready.dispose()

    app = FastAPI(title="PasarBench Agent Service", version=__version__, lifespan=lifespan,
                  description="The customer-service agent PasarBench measures, as a backend: "
                              "conversations, streamed turns, an audited and replayable "
                              "record of every tool call, and a cost ledger.")
    app.state.runtime, app.state.settings, app.state.metrics = runtime, settings, metrics
    app.state.deployment = deployment
    app.state.engine = engine
    told = {"at": -1e9}

    def database_down(err: BaseException) -> E.DatabaseUnavailable:
        """A database that did not answer in time, or could not (v83): 503,
        come back in a few seconds; counted by what it said, and logged by
        its type once a minute -- an outage is not a traceback a request."""
        from sqlalchemy.exc import TimeoutError as PoolTimeout
        if isinstance(err, DatabaseSilent):
            why = "silent"                      # refused at once: it has stopped answering
        elif type(getattr(err, "orig", None)).__name__ == "QueryCanceled":
            why = "statement_timeout"           # the server ended it, at 80% of the timeout
        elif isinstance(err, PoolTimeout):
            why = "pool"                        # no connection free in time
        else:
            why = "connection"                  # lost, refused, timed out, or shut down
        metrics.database_unavailable.labels(why).inc()
        if why == "silent":
            return E.DatabaseUnavailable(f"{err}; try again shortly", retry_after=5)
        waits = (f"{SQLITE_BUSY_SECONDS:g}s (SQLite's wait for its write lock)"
                 if is_sqlite(engine) else f"{settings.db_timeout:g}s (PASAR_DB_TIMEOUT)")
        if time.monotonic() - told["at"] > 60:
            told["at"] = time.monotonic()
            log.warning(f"the database did not answer ({why}: {type(err).__name__}) within "
                        f"{waits}; answered 503")
        return E.DatabaseUnavailable(
            f"the database did not answer within {waits}; try again shortly", retry_after=5)

    app.add_middleware(RequestGuard, settings=settings, keys=keys, tokens=tokens,
                       metrics=metrics, database_down=database_down)
    if settings.cors_origins:
        # A storefront's pages calling the API from her browser, with her
        # token (v88): those origins, and no cookie is ever asked for.
        from starlette.middleware.cors import CORSMiddleware
        app.add_middleware(CORSMiddleware, allow_origins=list(settings.cors_origins),
                           allow_methods=["GET", "POST"], allow_credentials=False,
                           allow_headers=["Authorization", "Content-Type", "Accept",
                                          "Idempotency-Key", "X-Request-ID"],
                           expose_headers=["X-Request-ID", "Idempotent-Replayed",
                                           "Retry-After"], max_age=600)
    app.add_middleware(Observe, metrics=metrics)

    @app.exception_handler(E.ServiceError)
    async def _service_error(request: Request, err: E.ServiceError) -> JSONResponse:
        return problem_response(err, request)

    @app.exception_handler(RequestValidationError)
    async def _invalid(request: Request, err: RequestValidationError) -> JSONResponse:
        detail = "; ".join(f"{'.'.join(str(p) for p in e.get('loc', ()))}: {e.get('msg')}"
                           for e in err.errors())[:1000]
        return problem_response(_Invalid(detail), request)

    @app.exception_handler(StarletteHTTPException)
    async def _http(request: Request, err: StarletteHTTPException) -> JSONResponse:
        e = E.ServiceError(str(err.detail))
        e.status, e.kind, e.title = err.status_code, f"http-{err.status_code}", str(err.detail)
        return problem_response(e, request)

    # A database that did not answer: handled where the routes' errors are,
    # not by the catch-all, which answers and then re-raises to the server.
    from sqlalchemy.exc import OperationalError
    from sqlalchemy.exc import TimeoutError as PoolTimeout

    @app.exception_handler(OperationalError)
    @app.exception_handler(PoolTimeout)
    async def _database(request: Request, err: Exception) -> JSONResponse:
        if unavailable(err):
            return problem_response(database_down(err), request)
        return unexpected(request, err)         # a conflict not tried again: a defect

    @app.exception_handler(Exception)
    async def _unexpected(request: Request, err: Exception) -> JSONResponse:
        if unavailable(err):
            return problem_response(database_down(err), request)
        return unexpected(request, err)

    def unexpected(request: Request, err: Exception) -> JSONResponse:
        log.error("unhandled", exc_info=err,
                  extra={"request_id": request.scope.get("state", {}).get("request_id")})
        return problem_response(E.ServiceError("an unexpected error; it has been logged"),
                                request)

    # --- who is calling ---------------------------------------------------
    def caller(request: Request,
               authorization: Annotated[str | None, Header()] = None) -> Caller:
        """The tenant's API key, or a customer's own token (v88) -- a JWT,
        which has two dots where a key has none. Either counts against the
        tenant's rate; a token first against its customer's own (v90), and a
        request refused there takes nothing of the tenant's."""
        state = request.scope["state"]
        who = state.pop("preauth_caller", None)
        if who is None:
            if not authorization or not authorization.startswith("Bearer "):
                raise E.Unauthorized("send Authorization: Bearer <API key or customer token>")
            given = authorization[7:].strip()
            if given.count(".") == 2:
                who = tokens.verify(given)
            else:
                found = keys.lookup(given)
                if found is None:
                    raise E.Unauthorized()
                who = Caller(found[0], key_id=found[1])
        state["tenant_id"], state["key_id"], state["user_id"] = (who.tenant_id, who.key_id,
                                                                  who.user_id)
        her = (customer_bucket("r", who.tenant_id, who.user_id)
               if who.user_id is not None and settings.customer_rate > 0 else None)
        refused = limits.take_hers(her, who.tenant_id)
        if refused is not None:
            scope, wait = refused
            if scope == "customer":
                metrics.rejections.labels("customer_rate_limited").inc()
                raise E.RateLimited(f"more than {settings.customer_rate:g} requests a second "
                                    f"from one customer", retry_after=wait, scope="customer")
            metrics.rejections.labels("rate_limited").inc()
            if who.user_id is not None:
                # Not her storefront's rate, nor how busy its others keep
                # it: the storefront's own (v90).
                raise E.RateLimited("too many requests to this storefront just now",
                                    retry_after=wait, scope="tenant")
            raise E.RateLimited(f"more than {settings.rate:g} requests a second",
                                retry_after=wait, scope="tenant")
        return who

    def tenant(who: Annotated[Caller, Depends(caller)]) -> str:
        """The tenant's API key alone: what is the storefront's, not hers --
        its ledger, the audit log (v88)."""
        if who.user_id is not None:
            raise E.Forbidden("a customer's token reaches her conversations; this is for the "
                              "storefront's API key")
        return who.tenant_id

    def scoped(who: Caller, key: str | None) -> str | None:
        """An Idempotency-Key, as it is kept. A customer's is hers (v88): kept
        as \\x1e, her id, \\x1f and the key -- her id holds neither -- so that it
        never meets another customer's, nor the storefront's, none of which
        begins with \\x1e (refused: the one key v87 took that v88 does not)."""
        if key is None:
            return None
        if who.user_id is None:
            if key.startswith(CUSTOMERS):
                raise E.BadRequest("Idempotency-Key: not beginning with \\x1e")
            return key
        if not key or len(key) > CUSTOMER_KEY_MAX or CONTROL.search(key):
            raise E.BadRequest(f"Idempotency-Key: 1 to {CUSTOMER_KEY_MAX} characters, none a "
                               f"control character, with a customer's token")
        return f"{CUSTOMERS}{who.user_id}\x1f{key}"

    def operator(authorization: Annotated[str | None, Header()] = None) -> None:
        token = settings.admin_token
        if not token:
            raise E.NotFound("the admin API is off: set PASAR_ADMIN_TOKEN, or use the CLI")
        given = (authorization or "")[7:].strip() if (authorization or "").startswith("Bearer ") else ""
        if not hmac.compare_digest(given.encode(), token.encode()):
            raise E.Unauthorized("the operator's token is needed here")

    Tenant = Annotated[str, Depends(tenant)]
    Who = Annotated[Caller, Depends(caller)]

    def hers(who: Caller, body: OpenConversation) -> tuple[str, str, str | None]:
        """A conversation a customer's token opens (v88): hers, on the model
        and in the market the storefront signed for -- the model it names or
        the default, the market it names or her own country. The body may
        repeat them, not choose others: what she is served, and what it costs
        the storefront, is the storefront's to say."""
        model = who.model or settings.default_model
        if body.user_id is not None and body.user_id != who.user_id:
            raise E.Forbidden("a customer's token opens conversations for her alone")
        if body.model is not None and body.model != model:
            raise E.Forbidden(f"the model is the one her token names, or the default: "
                              f"{model!r}")
        if who.market is not None and body.market not in (None, who.market):
            raise E.Forbidden(f"the market is the one her token names: {who.market!r}")
        # Naming none, it is her own country, which the body may repeat: the
        # conversation's opening refuses any other, where it reads her row.
        return who.user_id, model, who.market or body.market
    IdemKey = Annotated[str | None, Header(alias="Idempotency-Key")]

    def idempotent(tenant_id: str, key: str | None, request: Request, body: BaseModel,
                   stream: bool = False, cid: str | None = None) -> Response | None:
        """The stored answer, if this key has one -- the bytes the first
        request was sent; a stream asked for again gets its last event -- or
        None to run the request. `cid`: the conversation a message is for,
        whose erasure takes the key and its answer with it (v89)."""
        if key is None:
            return None
        rh = request_hash(request.method, request.url.path, body.model_dump_json().encode())
        request.state.idem_hash, request.state.idem_cid = rh, cid
        got = idem.begin(tenant_id, key, rh, cid)
        if isinstance(got, datetime):
            request.state.idem_held = got       # the hold, by its time (forget_later)
            return None
        status, stored = got
        replayed = {"Idempotent-Replayed": "true"}
        if stream and status == 200:
            data = stored if stored.isascii() else stored.translate(SEPARATORS)
            return Response(f"event: turn.completed\ndata: {data}\n\n",
                            media_type="text/event-stream", headers=replayed)
        return Response(stored, status_code=status, headers=replayed,
                        media_type=PROBLEM if status >= 400 else "application/json")

    def answered(request: Request, tenant_id: str, key: str | None,
                 response: JSONResponse) -> JSONResponse:
        """A response as it goes out, kept under its key if it has one -- and
        if the database does not answer that, the response goes out all the
        same, kept under the key once it does (Runtime.later): a request that
        was carried out is not told to try again (v83)."""
        if key:
            status, body = response.status_code, response.body.decode()
            rh, held = request.state.idem_hash, getattr(request.state, "idem_held", None)
            cid = getattr(request.state, "idem_cid", None)
            try:
                idem.complete(tenant_id, key, status, body, rh, held, cid)
            except Exception as e:
                if not unavailable(e):
                    raise
                runtime.later(("answer", tenant_id, key), lambda conn: idem.complete_in(
                    conn, tenant_id, key, status, body, rh, held, cid))
        return response

    def forget_later(request: Request, tenant_id: str, key: str | None,
                     turn: Turn | None = None, who: Caller | None = None) -> None:
        """The key of a request the database did not answer: forgotten as soon
        as it answers again (Runtime.later), so that the request can be sent
        again under it -- not held until it expires, a lease on, which would
        answer that retry 409 until then. As a crashed request's key would be,
        sooner: the turn may have done part of its work, which the retry's
        turn sees and goes on from (v83). Unless the turn finished: a turn
        whose last statement the database ran and whose answer was lost on
        the way back has its turn.completed, and the key keeps the answer it
        holds, so that the retry gets the turn back rather than running it
        again (v84)."""
        held = getattr(request.state, "idem_held", None)
        if not key or held is None:
            return
        rh = getattr(request.state, "idem_hash", None)
        cid = getattr(request.state, "idem_cid", None)

        def settle(conn: Any) -> None:
            done = None if turn is None else conn.execute(
                select(S.events.c.payload).where(
                    S.events.c.conversation_id == turn.cid, S.events.c.turn == turn.number,
                    S.events.c.type == "turn.completed")).first()
            if done is None:
                idem.forget_in(conn, tenant_id, key, held)
            else:
                body = JSONResponse(sent(TurnResult, to_her(who, done.payload))).body.decode()
                idem.complete_in(conn, tenant_id, key, 200, body, rh, held, cid)

        runtime.later(("key", tenant_id, key), settle)

    async def kept(request: Request, tenant_id: str, key: str | None,
                   response: JSONResponse) -> JSONResponse:
        """answered(), from a coroutine: the key's write in one of the turns'
        worker threads -- the last step of a turn."""
        if key:
            await runtime.in_thread(answered, request, tenant_id, key, response)
        return response

    def keepalive(tenant_id: str, key: str | None) -> Any:
        """A running request's key lives as long as its turn (the lease's heartbeat)."""
        return (lambda: idem.extend(tenant_id, key)) if key else None

    def failed(e: BaseException, request: Request) -> JSONResponse:
        """What a turn that began and then failed answers -- kept under the
        key like any answer: the turn may have changed things, and a retry
        must not run it again."""
        if isinstance(e, LeaseLost):
            return problem_response(E.Conflict(str(e)), request)
        if isinstance(e, E.ServiceError):
            return problem_response(e, request)
        if unavailable(e):
            return problem_response(database_down(e), request)
        log.error("turn failed", exc_info=e,
                  extra={"request_id": request.scope.get("state", {}).get("request_id")})
        return problem_response(E.ServiceError("the turn failed; it has been logged"), request)

    # --- health -----------------------------------------------------------
    @app.get("/healthz", tags=["ops"])
    def healthz() -> dict[str, str]:
        """The process is up."""
        return {"status": "ok", "version": __version__}

    @app.get("/readyz", tags=["ops"], responses={503: ERRORS[503]})
    async def readyz() -> dict[str, Any]:
        """The database answers -- within READY_SECONDS, whatever it does, so
        that a balancer stops sending traffic to a server whose database has
        gone silent (v83): a probe that does not hear back in time is
        answered 503 and its thread left to finish on its own, which the
        watchdog and connect_timeout bound -- and holds the schema: send
        traffic here."""
        def check() -> bool:
            # On a connection of its own, so that a pool busy with requests
            # is not taken for a database that does not answer; through the
            # pool while the database is taken to be silent, so that the
            # probe is refused at once, or is the trial that ends it.
            silence = getattr(engine, "pasar_silence", None)
            probe = engine if ready is None or (silence is not None and
                                                silence.since is not None) else ready
            with deadline(READY_SECONDS), probe.connect() as conn:
                conn.execute(text("SELECT 1"))
                # The newest table a turn's statements name (0008, v94), and
                # the newest columns an opening and a model call write (0009,
                # v95): a process started before `migrate` is not ready, where
                # it answered ready and failed every turn (v94's review).
                look = inspect(conn)
                return look.has_table("spend_days") and "policy_mode" in {
                    c["name"] for c in look.get_columns("tenants")} and "cache_write_tokens" in {
                    c["name"] for c in look.get_columns("usage_ledger")}
        try:
            with anyio.fail_after(READY_SECONDS):
                migrated = await anyio.to_thread.run_sync(check, abandon_on_cancel=True)
        except TimeoutError:
            raise E.Unavailable(f"database: no answer within {READY_SECONDS:g}s") from None
        except Exception as e:  # noqa: BLE001
            raise E.Unavailable(f"database: {type(e).__name__}") from None
        if not migrated:
            raise E.Unavailable("the database is not migrated to this version: run "
                                "`python -m pasarbench.service migrate`")
        return {"status": "ready", "database": engine.dialect.name,
                "turns_in_flight": runtime.in_flight}

    @app.get("/metrics", tags=["ops"], include_in_schema=False)
    def prometheus() -> Response:
        for provider, g in runtime.gates.snapshot().items():
            metrics.provider_in_flight.labels(provider).set(g["in_flight"])
        watchdog = getattr(engine, "pasar_watchdog", None)
        if watchdog is not None:
            metrics.db_watchdog_aborts.set(watchdog.aborted)
        silence = getattr(engine, "pasar_silence", None)
        if silence is not None:
            metrics.database_silent.set(0 if silence.since is None else 1)
        return Response(generate_latest(metrics.registry), media_type=CONTENT_TYPE_LATEST)

    # --- conversations ----------------------------------------------------
    @app.post("/v1/conversations", status_code=201, response_model=Conversation,
              tags=["conversations"], responses=TOKEN_ERRORS)
    def open_conversation(body: OpenConversation, request: Request, who: Who,
                          idempotency_key: IdemKey = None) -> Any:
        """Open a conversation for one of the tenant's customers -- with her
        own token, for her, on the model and market her token names (v88)."""
        tenant_id, user_id, model, market = who.tenant_id, body.user_id, body.model, body.market
        if who.user_id is None and user_id is None:
            raise _Invalid("body.user_id: Field required")
        if who.user_id is not None:
            user_id, model, market = hers(who, body)
        idempotency_key = scoped(who, idempotency_key)
        if (stored := idempotent(tenant_id, idempotency_key, request, body)) is not None:
            return stored
        try:
            out = conversation_to_her(who, sent(Conversation, runtime.open_conversation(
                tenant_id, user_id, model, market,
                her_country=who.user_id is not None and who.market is None)))
        except BaseException as e:
            # One transaction, rolled back: nothing happened, and the key is
            # free -- now, or if the database did not answer, once it does.
            if idempotency_key and unavailable(e):
                forget_later(request, tenant_id, idempotency_key)
            elif idempotency_key:
                idem.abandon(tenant_id, idempotency_key, getattr(request.state, "idem_held",
                                                                 None))
            raise
        return answered(request, tenant_id, idempotency_key, JSONResponse(out, status_code=201))

    @app.get("/v1/conversations", response_model=ConversationPage, tags=["conversations"],
             responses=TOKEN_ERRORS)
    def list_conversations(who: Who,
                           user_id: Annotated[str | None, Query(pattern=NAME)] = None,
                           limit: Annotated[int, Query(ge=1, le=200)] = 50,
                           before: Annotated[str | None,
                                             Query(pattern=CONVERSATION_ID)] = None) -> Any:
        """The tenant's conversations, newest first; with a customer's token, hers."""
        page = runtime.list_conversations(who.tenant_id, user_id, limit, before, who.user_id)
        return {**page, "data": [conversation_to_her(who, x) for x in page["data"]]}

    @app.get("/v1/conversations/{cid}", response_model=Conversation, tags=["conversations"],
             responses=TOKEN_ERRORS)
    def get_conversation(cid: Cid, who: Who) -> Any:
        return conversation_to_her(who, runtime.get_conversation(who.tenant_id, cid,
                                                                 who.user_id))

    @app.post("/v1/conversations/{cid}/close", response_model=Conversation,
              tags=["conversations"], responses=TOKEN_ERRORS)
    def close_conversation(cid: Cid, who: Who) -> Any:
        return conversation_to_her(who, runtime.close(who.tenant_id, cid, who.user_id))

    @app.get("/v1/conversations/{cid}/messages", response_model=list[TranscriptMessage],
             response_model_exclude_none=True, tags=["conversations"], responses=TOKEN_ERRORS)
    def transcript(cid: Cid, who: Who, include_system: bool = False) -> Any:
        """Every message, as the model saw them: the customer's, the agent's,
        the tools' answers -- and the system prompt, to the storefront's key
        (a customer's token: 403)."""
        if include_system and who.user_id is not None:
            raise E.Forbidden("the system prompt is the storefront's")
        return runtime.messages(who.tenant_id, cid, include_system, who.user_id)

    @app.get("/v1/conversations/{cid}/events", response_model=list[Event],
             tags=["conversations"], responses=TOKEN_ERRORS)
    def events(cid: Cid, who: Who, after: Annotated[int, Query(ge=0, le=2 ** 63 - 1)] = 0,
               limit: Annotated[int, Query(ge=1, le=1000)] = 500) -> Any:
        """What the turns did, step by step: a stream's events, kept. Pass the
        last id you have as `after` to pick up where a dropped stream left off."""
        return [event_to_her(who, ev)
                for ev in runtime.events(who.tenant_id, cid, after, limit, who.user_id)]

    @app.get("/v1/conversations/{cid}/tool-calls", response_model=list[AuditedToolCall],
             tags=["audit"], responses=TOKEN_ERRORS)
    def audit(cid: Cid, tenant_id: Tenant) -> Any:
        """Every tool call, as the audit log keeps it: the storefront's, not
        a customer's (her token: 403) -- it holds the tenant's own count of
        writes (world_seq) and the ids it drew. What she was told of each
        call is in her events (tool.result)."""
        return runtime.tool_calls(tenant_id, cid)

    @app.post("/v1/conversations/{cid}/messages", response_model=TurnResult,
              tags=["conversations"],
              responses={**TOKEN_ERRORS, 200: {"content": {"text/event-stream": {}}}})
    async def post_message(cid: Cid, body: CustomerMessage, request: Request,
                           who: Who, idempotency_key: IdemKey = None,
                           stream: bool = False) -> Any:
        """The customer's message. The answer is the agent's reply when the
        turn is done -- or, with `stream=true` (or Accept: text/event-stream),
        Server-Sent Events as it runs: turn.started, model.call, tool.result
        ..., turn.completed -- and, as the model says it, its text (v87:
        model.delta, and model.retracted for an attempt that failed after it).
        A client that loses the stream loses nothing the conversation keeps:
        the turn runs to its end, GET .../events?after= has every event with
        an id, and each step's text is its model.call's."""
        stream = stream or "text/event-stream" in request.headers.get("accept", "")
        thread = anyio.to_thread.run_sync
        tenant_id, idempotency_key = who.tenant_id, scoped(who, idempotency_key)
        if idempotency_key is not None:
            stored = await thread(idempotent, tenant_id, idempotency_key, request, body, stream,
                                  cid)
            if stored is not None:
                return stored
        try:
            turn = await runtime.abegin_turn(tenant_id, cid, who.user_id)
        except BaseException as e:
            # Turned away before anything was written: the key is free -- now,
            # or if the database did not answer, once it does.
            if idempotency_key and unavailable(e):
                forget_later(request, tenant_id, idempotency_key)
            elif idempotency_key:
                await thread(idem.abandon, tenant_id, idempotency_key,
                             getattr(request.state, "idem_held", None))
            raise
        if stream:
            return streamed(turn, body.content, tenant_id, idempotency_key, request, who)
        try:
            response = JSONResponse(sent(TurnResult, to_her(who, await turn.arun(
                body.content, keepalive=keepalive(tenant_id, idempotency_key)))))
        except asyncio.CancelledError:
            # The process is going: its lease and its key's row expire as a
            # crash's would, and the next turn answers what it left unanswered.
            raise
        except BaseException as e:  # noqa: BLE001 -- answered, and the answer kept
            response = failed(e, request)
            if unavailable(e):
                # Not kept: the database that did not answer would be asked
                # again, for as long. The key is settled once it answers.
                forget_later(request, tenant_id, idempotency_key, turn, who)
                return response
        return await kept(request, tenant_id, idempotency_key, response)

    def streamed(turn: Turn, content: str, tenant_id: str, key: str | None,
                 request: Request, who: Caller | None = None) -> StreamingResponse:
        """The turn as a task of its own, started here -- not when the stream
        is first read, which a client gone before the response starts never
        does: the turn runs to its end, gives its lease and slot back and keeps
        its answer under the key, whether or not anyone reads the stream.

        The model's text comes as it is said (v87): model.delta frames, which
        no row holds and so carry no id. An attempt's first is sent at once;
        what it says next waits for DELTA_SECONDS after the frame before, or
        for the client to read, running together into one frame -- and any
        other event, the error and the end too, sends it first, so the order is
        the order it was said in. None is queued once the client has gone."""
        queue: asyncio.Queue[tuple[str, Any]] = asyncio.Queue()
        loop = asyncio.get_running_loop()
        reading = [True]                # until the client goes
        said: deque[dict] = deque()     # deltas not written yet, in order
        # The delta that may take more of what is said (not yet written, no
        # other event queued since), the timer that queues it, when the last
        # delta was queued, and whose it was (step, attempt).
        state: dict[str, Any] = {"open": None, "timer": None, "last": -DELTA_SECONDS,
                                 "whose": None}

        def release() -> None:
            state["timer"] = None
            state["last"] = loop.time()
            queue.put_nowait(("said", None))

        def flush() -> None:
            """A delta waiting on its timer, queued now: something else follows it."""
            if state["timer"] is not None:
                state["timer"].cancel()
                release()
            state["open"] = None

        def emit(ev: dict) -> None:
            if not reading[0]:
                return
            if ev["type"] == "model.delta":
                open_, d = state["open"], ev["data"]
                if open_ is not None and open_["data"]["step"] == d["step"] \
                        and open_["data"]["attempt"] == d["attempt"]:
                    open_["parts"].append(d["text"])
                    return
                flush()                            # another attempt's frame waits: it goes first
                state["open"] = entry = {"type": ev["type"], "data": dict(d),
                                         "parts": [d["text"]]}
                said.append(entry)
                whose, state["whose"] = state["whose"], (d["step"], d["attempt"])
                wait = state["last"] + DELTA_SECONDS - loop.time()
                if wait > 0 and whose == state["whose"]:
                    state["timer"] = loop.call_later(wait, release)
                else:                              # an attempt's first: at once
                    release()
                return
            flush()
            queue.put_nowait(("event", event_to_her(who, ev)))

        async def work() -> None:
            try:
                out = sent(TurnResult, to_her(who, await turn.arun(
                    content, emit=emit, keepalive=keepalive(tenant_id, key))))
                await kept(request, tenant_id, key, JSONResponse(out))
                flush()
                queue.put_nowait(("done", out))
            except asyncio.CancelledError:
                flush()
                queue.put_nowait(("done", None))
                raise
            except BaseException as e:  # noqa: BLE001 -- told to the stream, and kept
                response = failed(e, request)
                try:
                    if not unavailable(e):      # (not asked again: post_message says why)
                        await kept(request, tenant_id, key, response)
                    else:
                        forget_later(request, tenant_id, key, turn, who)
                finally:
                    flush()
                    queue.put_nowait(("error", response.body.decode()))

        try:
            task = asyncio.get_running_loop().create_task(work())
        except BaseException:
            turn.release()              # the slot and the lease back, not held to expiry
            raise
        streams.add(task)
        task.add_done_callback(streams.discard)

        async def events() -> AsyncIterator[bytes]:
            try:
                while True:
                    kind, item = await queue.get()
                    if kind == "said":
                        item = said.popleft()
                        if item is state["open"]:
                            state["open"] = None    # written: what is said next is a new frame
                        parts = item.get("parts")
                        if parts is not None and len(parts) > 1:
                            item["data"]["text"] = "".join(parts)
                    if kind in ("event", "said"):
                        data = json.dumps(item["data"], ensure_ascii=False, default=str)
                        if not data.isascii():
                            data = data.translate(SEPARATORS)
                        # An id is a row's: a frame no row holds has none (v87).
                        head = f"id: {item['id']}\n" if "id" in item else ""
                        yield f"{head}event: {item['type']}\ndata: {data}\n\n".encode()
                    elif kind == "error":
                        data = item if item.isascii() else item.translate(SEPARATORS)
                        yield f"event: error\ndata: {data}\n\n".encode()
                        return
                    else:
                        return
            finally:
                reading[0] = False      # gone, or done: nothing more is queued for it
                if state["timer"] is not None:
                    state["timer"].cancel()
                said.clear()

        return StreamingResponse(events(), media_type="text/event-stream",
                                 headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"})

    # --- usage --------------------------------------------------------------
    @app.get("/v1/usage", response_model=list[UsageRow], tags=["usage"], responses=TOKEN_ERRORS)
    def usage(tenant_id: Tenant,
              group_by: Annotated[str, Query(pattern="^(model|day|conversation)$")] = "model",
              since: Annotated[str | None, Query(pattern=r"^\d{4}-\d{2}-\d{2}$")] = None,
              until: Annotated[str | None, Query(pattern=r"^\d{4}-\d{2}-\d{2}$")] = None) -> Any:
        """What the tenant's model calls cost, from the ledger: exact to the
        picodollar, UTC days, `until` exclusive."""
        def day(d: str | None) -> datetime | None:
            return None if d is None else datetime.strptime(d, "%Y-%m-%d").replace(
                tzinfo=timezone.utc)
        with engine.connect() as conn:
            return usage_report(conn, tenant_id, group_by, day(since), day(until))

    # --- erasure (v89) ------------------------------------------------------
    @app.post("/v1/conversations/{cid}/erase", response_model=Conversation, tags=["erasure"],
              responses=TOKEN_ERRORS)
    def erase_conversation(cid: Cid, tenant_id: Tenant) -> Any:
        """What was said in the conversation, erased (erasure.py): its
        messages, its events (one, conversation.erased, is left), its tool
        calls' arguments, errors and ids and a tool's name the model made up,
        the answers kept for retries of its messages -- and it is closed. Its row,
        its counts and its cost, and the ledger's and the audit log's rows,
        stay, by id. The storefront's API key (a customer's token: 403); 409
        while a turn runs in it. Asked again, the same answer."""
        if erasure.erase_conversation(engine, tenant_id, cid):
            runtime.histories.erased(cid)
            metrics.conversations_erased.labels("request").inc()
        return runtime.get_conversation(tenant_id, cid)

    @app.post("/v1/customers/{user_id}/erase", response_model=CustomerErased,
              tags=["erasure"], responses=TOKEN_ERRORS)
    def erase_customer(user_id: Annotated[str, Path(pattern=NAME)], tenant_id: Tenant) -> Any:
        """Every conversation of the customer's, erased as one is, and her
        world (v91): her name, email and phone, her orders' addresses, her
        cards' last digits, and the reasons and messages tools wrote in her
        rows and the tickets that quote them -- all or none: 409 while a turn
        runs in one of her conversations (try again after it), 404 for a
        customer the tenant does not have. No conversation is opened for her
        after (409 customer-erased). Her conversations are closed in one
        transaction and their text erased after, a batch at a time; a 503
        part way leaves the rest closed, for this asked again, or the next
        sweep, to finish (erasure.py)."""
        done = erasure.erase_customer(engine, tenant_id, user_id,
                                      forget=runtime.histories.erased)
        if done.texts:
            # Those whose text it erased: one another eraser took is counted
            # by it (each once).
            metrics.conversations_erased.labels("request").inc(done.texts)
        return {"user_id": user_id, "erased": done.conversations, "world": done.world}

    def retention_view(days: int | None) -> dict[str, Any]:
        return {"days": days, "deployment_days": settings.retention_days,
                "effective_days": days or settings.retention_days,
                "sweep_seconds": settings.retention_sweep_seconds}

    @app.get("/v1/retention", response_model=Retention, tags=["erasure"],
             responses=TOKEN_ERRORS)
    def get_retention(tenant_id: Tenant) -> Any:
        """How long what the tenant's customers say is kept: a conversation's
        text is erased this many days after its last turn or its closing."""
        return retention_view(erasure.retention(engine, tenant_id)[1])

    @app.put("/v1/retention", response_model=Retention, tags=["erasure"],
             responses=TOKEN_ERRORS)
    def put_retention(body: SetRetention, tenant_id: Tenant) -> Any:
        """The tenant's own period, from the next sweep on (null: the
        deployment's). A shorter one erases, at that sweep, every
        conversation already past it."""
        erasure.set_retention(engine, tenant_id, body.days)
        return retention_view(body.days)

    def policy_view(mode: str | None) -> dict[str, Any]:
        return {"policy_mode": mode, "deployment_mode": settings.policy_mode,
                "effective_mode": mode or settings.policy_mode}

    @app.get("/v1/policy", response_model=Policy, tags=["conversations"],
             responses=TOKEN_ERRORS)
    def get_policy(tenant_id: Tenant) -> Any:
        """How the tenant's agent is given the policy (v95)."""
        return policy_view(tenant_policy(engine, tenant_id)[1])

    @app.put("/v1/policy", response_model=Policy, tags=["conversations"],
             responses=TOKEN_ERRORS)
    def put_policy(body: SetPolicy, tenant_id: Tenant) -> Any:
        """The tenant's own policy mode (null: the deployment's), for the
        conversations it opens from now on: one already open keeps the
        prompt it was opened with."""
        set_tenant_policy(engine, tenant_id, body.policy_mode)
        return policy_view(body.policy_mode)

    # --- the operator -------------------------------------------------------
    Operator = Depends(operator)

    @app.post("/v1/admin/tenants", status_code=201, response_model=TenantCreated,
              tags=["admin"], dependencies=[Operator], responses=ERRORS)
    def new_tenant(body: NewTenant) -> Any:
        """A tenant, its starting world and its first API key."""
        budget = None
        if body.daily_budget_usd is not None:
            try:
                budget = usd_to_picousd(body.daily_budget_usd)
            except InvalidOperation:
                raise E.BadRequest("daily_budget_usd is a decimal string, e.g. \"25.00\"")
        with engine.connect() as conn:
            if conn.execute(select(S.tenants.c.tenant_id).where(
                    S.tenants.c.tenant_id == body.tenant_id)).first() is not None:
                raise E.Conflict(f"tenant {body.tenant_id!r} exists")
        try:
            digest = seed_tenant(engine, body.tenant_id, body.name, body.world, budget)
        except ValueError as e:
            raise E.BadRequest(str(e)) from None
        if body.retention_days is not None:
            erasure.set_retention(engine, body.tenant_id, body.retention_days)
        if body.policy_mode is not None:
            set_tenant_policy(engine, body.tenant_id, body.policy_mode)
        key_id, secret = create_key(engine, body.tenant_id)
        return {"tenant_id": body.tenant_id, "world": body.world, "world_digest": digest,
                "key_id": key_id, "api_key": secret}

    @app.post("/v1/admin/tenants/{tenant_id}/keys", status_code=201, response_model=KeyCreated,
              tags=["admin"], dependencies=[Operator], responses=ERRORS)
    def new_key(tenant_id: Annotated[str, Path(pattern=TENANT_ID)]) -> Any:
        key_id, secret = create_key(engine, tenant_id)
        return {"key_id": key_id, "api_key": secret}

    @app.post("/v1/admin/keys/{key_id}/revoke", status_code=204, tags=["admin"],
              dependencies=[Operator], responses=ERRORS)
    def revoke(key_id: Annotated[str, Path(pattern=KEY_ID)]) -> Response:
        """Within 30 seconds every process refuses it (auth.KeyCache)."""
        if not revoke_key(engine, key_id):
            raise E.NotFound(f"no live key {key_id!r}")
        return Response(status_code=204)

    @app.post("/v1/admin/tenants/{tenant_id}/token-keys", status_code=201,
              response_model=TokenKeyCreated, tags=["admin"], dependencies=[Operator],
              responses=ERRORS)
    def new_token_key(tenant_id: Annotated[str, Path(pattern=TENANT_ID)]) -> Any:
        """A key the tenant's storefront signs its customers' tokens with (v88,
        tokens.py): shown once and kept nowhere -- derived again from
        PASAR_TOKEN_SECRET and the key's row when a token comes. 409 while the
        deployment has no PASAR_TOKEN_SECRET, or the database is not migrated
        to 0004."""
        try:
            key_id, key = create_token_key(engine, settings.token_secret, tenant_id)
        except ValueError as e:
            raise E.Conflict(str(e)) from None
        return {"key_id": key_id, "token_key": key}

    @app.post("/v1/admin/token-keys/{key_id}/revoke", status_code=204, tags=["admin"],
              dependencies=[Operator], responses=ERRORS)
    def revoke_token(key_id: Annotated[str, Path(pattern=TOKEN_KEY_ID)]) -> Response:
        """Within 30 seconds every process refuses the tokens it signed
        (tokens.Tokens)."""
        try:
            revoked = revoke_token_key(engine, key_id)
        except ValueError as e:
            raise E.Conflict(str(e)) from None
        if not revoked:
            raise E.NotFound(f"no live token key {key_id!r}")
        return Response(status_code=204)

    @app.get("/v1/admin/tenants/{tenant_id}/replay", tags=["admin"], dependencies=[Operator],
             responses=ERRORS)
    def replay(tenant_id: Annotated[str, Path(pattern=TENANT_ID)]) -> dict[str, Any]:
        """Every tool call the tenant's conversations made, run again against
        its starting world, and compared (replay.py)."""
        try:
            return replay_tenant(engine, tenant_id)
        except Exception as e:
            if "no tenant" in str(e):
                raise E.NotFound(str(e)) from None
            raise

    @app.get("/v1/admin/outbox", tags=["admin"], dependencies=[Operator], responses=ERRORS)
    def outbox(limit: Annotated[int, Query(ge=1, le=1000)] = 100,
               failed: bool = False) -> list[dict[str, Any]]:
        """Tickets not yet delivered -- an escalation is a ticket for a human:
        a poller reads them here and acknowledges each once delivered. A
        tenant with a helpdesk has its tickets delivered by the service
        (v93), and they are not listed. With `failed=true`: the tickets the
        service gave up on, any tenant's, with how many attempts and why
        the last failed."""
        o, h = S.outbox, S.helpdesks
        if failed:
            q = select(o).where(o.c.delivered_at.is_(None), o.c.failed_at.is_not(None))
        else:
            q = select(o).where(o.c.delivered_at.is_(None), o.c.failed_at.is_(None),
                                ~select(h.c.tenant_id).where(h.c.tenant_id == o.c.tenant_id)
                                .exists())
        with engine.connect() as conn:
            rows = conn.execute(q.order_by(o.c.event_id).limit(limit))
            return [{"event_id": r.event_id, "tenant_id": r.tenant_id, "topic": r.topic,
                     "payload": r.payload, "created_at": iso(r.created_at),
                     **({"attempts": r.attempts, "last_error": r.last_error,
                         "failed_at": iso(r.failed_at)} if failed else {})} for r in rows]

    @app.post("/v1/admin/outbox/retry", tags=["admin"], dependencies=[Operator],
              responses=ERRORS)
    def outbox_retry(body: OutboxAck) -> dict[str, int]:
        """Tickets the service gave up on, sent again (v93): due now, each
        with all its attempts again. Those not given up on are left."""
        return {"requeued": R.send_again(engine, body.event_ids)}

    @app.put("/v1/admin/tenants/{tenant_id}/helpdesk", response_model=HelpdeskSet,
             tags=["admin"], dependencies=[Operator], responses=ERRORS)
    def put_helpdesk(tenant_id: Annotated[str, Path(pattern=TENANT_ID)],
                     body: SetHelpdesk) -> Any:
        """Where the tenant's tickets are delivered from now (v93, relay.py),
        and the key each delivery is signed with -- shown once; set again, a
        new key. 409 while the deployment has no PASAR_RELAY_SECRET."""
        if not settings.relay_secret:
            raise E.Conflict("tickets are not relayed here: set PASAR_RELAY_SECRET, the "
                             "same on every process of the deployment")
        try:
            key_id, key = R.set_helpdesk(engine, settings.relay_secret, tenant_id, body.url)
        except ValueError as e:
            raise E.BadRequest(str(e)) from None
        return {"tenant_id": tenant_id, "url": R.shown(body.url), "key_id": key_id,
                "signing_key": key}

    @app.get("/v1/admin/tenants/{tenant_id}/helpdesk", response_model=Helpdesk,
             tags=["admin"], dependencies=[Operator], responses=ERRORS)
    def get_helpdesk(tenant_id: Annotated[str, Path(pattern=TENANT_ID)]) -> Any:
        found = R.helpdesk(engine, tenant_id)
        if found is None:
            raise E.NotFound(f"tenant {tenant_id!r} has no helpdesk")
        return found

    @app.delete("/v1/admin/tenants/{tenant_id}/helpdesk", status_code=204, tags=["admin"],
                dependencies=[Operator], responses=ERRORS)
    def delete_helpdesk(tenant_id: Annotated[str, Path(pattern=TENANT_ID)]) -> Response:
        """Its tickets wait for a poller again (GET /v1/admin/outbox)."""
        if not R.remove_helpdesk(engine, tenant_id):
            raise E.NotFound(f"tenant {tenant_id!r} has no helpdesk")
        return Response(status_code=204)

    @app.post("/v1/admin/outbox/ack", tags=["admin"], dependencies=[Operator], responses=ERRORS)
    def outbox_ack(body: OutboxAck) -> dict[str, int]:
        o = S.outbox
        with transaction(engine, write=True) as conn:
            n = conn.execute(update(o).where(o.c.event_id.in_(body.event_ids),
                                             o.c.delivered_at.is_(None))
                             .values(delivered_at=utcnow(), attempts=o.c.attempts + 1)).rowcount
        return {"acknowledged": n}

    @app.get("/v1/admin/gates", tags=["admin"], dependencies=[Operator], responses=ERRORS)
    def gates() -> dict[str, Any]:
        """Each model provider's gate in this process: calls in flight, this
        process's share of its limit, retries, its breaker."""
        return {"providers": runtime.gates.snapshot(), "turns_in_flight": runtime.in_flight}

    @app.get("/v1/admin/nodes", tags=["admin"], dependencies=[Operator], responses=ERRORS)
    def nodes() -> dict[str, Any]:
        """The processes that share the deployment's limits, as the database
        has them, and what this one -- the process the request reached --
        counts: its share of each provider's limit, the breakers it holds open
        for another (v82)."""
        if deployment is None:
            return {"limits": "process", "setting": settings.limits, "node": runtime.node,
                    "processes": None,
                    "provider_concurrency": {"deployment": None,
                                             "this_process": settings.provider_concurrency},
                    "tenant_rate": {"per_second": settings.rate, "burst": settings.burst,
                                    "kept_for_key": reserve(settings.burst), "shared": False},
                    "customer_rate": {"per_second": settings.customer_rate,
                                      "burst": settings.customer_burst, "shared": False},
                    "customer_turns": {"an_hour": settings.customer_turns_hour,
                                       "burst": settings.customer_turns_burst,
                                       "shared": False}}
        return deployment.view()

    @app.get("/v1/admin/profile", tags=["admin"], dependencies=[Operator], responses=ERRORS)
    def profile(seconds: Annotated[float, Query(gt=0, le=MAX_SECONDS)] = 30,
                interval_ms: Annotated[float, Query(ge=1, le=1000)] = 10) -> dict[str, Any]:
        """Where this process's CPU goes: every thread sampled for `seconds`,
        or until DELETE /v1/admin/profile (profiling.py). A server of several
        processes answers for the one the request reached."""
        try:
            sampler = Sampler(interval_ms / 1000).start()
        except Busy as e:
            raise E.Conflict(str(e)) from None
        try:
            sampler.wait(seconds)
        finally:
            report = sampler.stop()
        return report

    @app.delete("/v1/admin/profile", status_code=204, tags=["admin"], dependencies=[Operator],
                responses=ERRORS)
    def end_profile() -> Response:
        """End this process's running profile now: its GET answers."""
        sampler = running()
        if sampler is None:
            raise E.NotFound("no profile is running in this process")
        sampler.end()
        return Response(status_code=204)

    return app


class _Invalid(E.ServiceError):
    status, kind, title = 422, "invalid-request", "The request is not valid"

