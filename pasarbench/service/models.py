"""
The models a conversation can run on, and the backends that call them.

    mock                 the service's own agent, rule-based: no key, no network,
                         the same answer to the same conversation every time. It
                         reads the customer's messages for an order id, the four
                         digits of her phone and what she asks for -- the status,
                         tracking, a cancellation, an address change, a voucher, a
                         human -- calls the tools a careful agent would, in the
                         order the policy wants (identity first), and answers from
                         what they returned. Load tests run on it: real tool calls,
                         real writes, real locks, the model's latency simulated
                         (PASAR_MOCK_LATENCY_MS) and its tokens estimated and priced
                         as DeepSeek-V4.1-Flash, so the ledger sees realistic sums.
    scripted:<task_id>   the task's reference solution, step by step: what the
                         parity test runs to show the service and the benchmark
                         reach the same verdict on every task.
    deepseek-v4-pro      DeepSeek's API as RUNBOOK 1s runs it: temperature 0,
    deepseek-flash       thinking off, 2,048 tokens a step.
    PASAR_MODELS_FILE    more, as JSON (deploy/models.example.json): a name, the
                         API it speaks, the endpoint, the request settings and the
                         price-book row it is charged at.

A model needs a price: a conversation is never opened on a model the price
book cannot charge for. A real model needs its provider's key, read from that
provider's own variables only (pasarbench.sweep.key_for, without the run-wide
PASARBENCH_API_KEY): a key never goes to another provider's endpoint.

A model call is a coroutine (v81, `achat`): the benchmark's backend builds the
request and reads the answer, as it does in a run, and the service's
Transport sends it -- asynchronously, so a turn waiting on its model holds no
thread, and over connections kept alive. A backend with no request() of its
own (a test's, the harness's fakes) is called in a worker thread.
"""

from __future__ import annotations

import asyncio
import json
import re
import ssl
import sys
import threading
import time
import urllib.error
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable

from ..harness.types import Message, ModelResponse, ToolCall, Usage, approx_tokens


class ModelError(Exception):
    """A model a conversation cannot be opened on: unknown, not allowed, or
    not ready (no key)."""


@dataclass(frozen=True)
class ModelSpec:
    name: str                       # what a conversation asks for
    provider: str                   # the provider, as the price book and the gates know it
    model: str                      # the provider's own name for it
    api: str                        # mock | scripted | chat | messages | responses
    base_url: str = ""
    extra_body: dict[str, Any] = field(default_factory=dict, hash=False, compare=False)
    temperature: float | None = 0.0
    max_tokens: int = 2048
    price_model: str = ""           # the price-book row, if not `model`
    # Its requests mark what the provider is to cache (v95): Anthropic's
    # messages API caches a prompt only up to a block marked cache_control.
    cache_marks: bool = False

    def settings(self) -> dict[str, Any]:
        """What a conversation records about the model it ran on."""
        return {"provider": self.provider, "model": self.model, "api": self.api,
                "base_url": self.base_url or None, "extra_body": dict(self.extra_body),
                "temperature": self.temperature, "max_tokens": self.max_tokens,
                **({"cache_marks": True} if self.cache_marks else {})}

    @property
    def priced_as(self) -> tuple[str, str]:
        return self.provider, self.price_model or self.model


DEEPSEEK = "https://api.deepseek.com/v1"
NO_THINKING = {"thinking": {"type": "disabled"}}
BUILTIN: dict[str, ModelSpec] = {
    "mock": ModelSpec("mock", "local", "mock", "mock", temperature=None),
    "deepseek-v4-pro": ModelSpec("deepseek-v4-pro", "deepseek", "deepseek-v4-pro", "chat",
                                 DEEPSEEK, NO_THINKING),
    "deepseek-flash": ModelSpec("deepseek-flash", "deepseek", "deepseek-flash", "chat",
                                DEEPSEEK, NO_THINKING),
}
APIS = ("chat", "messages", "responses")


def _solutions() -> dict[str, list]:
    from ..generate import generate
    from ..run import SOLUTIONS
    out = dict(SOLUTIONS)
    for edition in (1, 2, 3):
        out.update(generate(edition=edition)[1] if edition > 1 else generate()[1])
    return out


_SOLUTIONS: dict[str, list] | None = None


def solutions() -> dict[str, list]:
    global _SOLUTIONS
    if _SOLUTIONS is None:
        _SOLUTIONS = _solutions()
    return _SOLUTIONS


# The mock's streamed pieces (v87): this many characters each, about a token
# (approx_tokens counts four characters a token).
CHUNK = 4

# How long a stream is read on after its last event, or after the error it
# sent (v87): long enough for the end of a response that ends at once, which
# keeps its connection for the next call; no longer, for one held open.
DRAIN_SECONDS = 0.25

# urllib's own user agent, which every request of the benchmark's runs carried
# unless its backend set one (a gateway's): the same here.
URLLIB_AGENT = "Python-urllib/%d.%d" % sys.version_info[:2]


class Transport:
    """How the service sends a backend's request: what the benchmark's
    backends._post sends -- the backend's body and headers, its timeout, no
    redirect followed, the system's certificates and proxies -- but from a
    coroutine, so the wait holds no thread, and over connections kept alive
    (urllib opens one, and a TLS session, for every call). It fails as _post
    fails, so the gate retries what it retried: a refusal as the same
    RuntimeError (backends.refused), a timeout as TimeoutError, a connection
    not made as URLError, one dropped as ConnectionResetError.

    One client per event loop (a client's connections belong to the loop that
    opened them): the server has one; a test client may run several."""

    def __init__(self, stream_coalesce_seconds: float = 0.0) -> None:
        self._clients: dict[int, tuple[asyncio.AbstractEventLoop, Any]] = {}
        self._lock = threading.Lock()
        self.stream_coalesce_seconds = max(0.0, float(stream_coalesce_seconds))

    def _client(self) -> Any:
        import httpx
        loop = asyncio.get_running_loop()
        with self._lock:
            got = self._clients.get(id(loop))
            if got is not None and got[0] is loop and not got[1].is_closed:
                return got[1]
            for k in [k for k, (lp, _c) in self._clients.items() if lp.is_closed()]:
                del self._clients[k]
            client = httpx.AsyncClient(
                verify=ssl.create_default_context(), follow_redirects=False,
                headers={"User-Agent": URLLIB_AGENT, "Accept-Encoding": "identity"},
                limits=httpx.Limits(max_connections=None, max_keepalive_connections=64))
            self._clients[id(loop)] = (loop, client)
            return client

    async def post(self, url: str, payload: dict, headers: dict,
                   timeout: float = 120.0) -> dict:
        import httpx

        from ..harness.backends import refused, unsent
        unsent(url)
        body = json.dumps(payload).encode()
        try:
            r = await self._client().post(url, content=body, headers=headers, timeout=timeout)
        except httpx.TimeoutException as e:
            raise TimeoutError("timed out") from e
        except httpx.ConnectError as e:
            raise urllib.error.URLError(str(e) or type(e).__name__) from e
        except (httpx.NetworkError, httpx.RemoteProtocolError) as e:
            raise ConnectionResetError(f"Connection reset: {type(e).__name__}: {e}") from e
        if not 200 <= r.status_code < 300:
            raise refused(url, r.status_code, r.content)
        return json.loads(r.content.decode())

    async def stream(self, url: str, payload: dict, headers: dict,
                     on_event: Callable[[str, str], bool], timeout: float = 120.0,
                     *, coalesce_after: Callable[[], bool] | None = None,
                     coalesce_seconds: float | None = None) -> Any:
        """post(), its answer read as Server-Sent Events as they come (v87):
        each event's name and data to `on_event`, until it says the answer is
        over (True). It fails as post() fails -- while it reads, too: a
        connection dropped mid-answer is a connection reset, a read that
        stalls a timeout -- and the whole call is held to `timeout`, not each
        read: a provider that trickles is a timeout. What `on_event` raises (an
        error the provider sent in the stream) is raised once the response has
        ended, read on for DRAIN_SECONDS at most, as the rest of an answer is:
        a response read to its end keeps its connection for the next call.

        With `coalesce_seconds` > 0 (or `self.stream_coalesce_seconds` > 0,
        v92, Roadmap #6), once `coalesce_after()` turns true (after the step's
        first text delta has been emitted, preserving TTFT), pauses briefly
        between socket reads so the kernel buffer batches multiple provider
        SSE events per event-loop wakeup.

        A 2xx answer that is not an event stream (a provider that ignored
        "stream") is returned whole, as post() returns it."""
        import anyio
        import httpx

        from ..harness.backends import refused, unsent
        unsent(url)
        body = json.dumps(payload).encode()
        gap = (self.stream_coalesce_seconds if coalesce_seconds is None
               else max(0.0, float(coalesce_seconds)))
        failed: BaseException | None = None
        over = False                            # every event read: the rest is drained
        try:
            with anyio.fail_after(timeout):
                # No timeout a read: fail_after holds the whole call to it.
                async with self._client().stream(
                        "POST", url, content=body, headers=headers,
                        timeout=httpx.Timeout(timeout, read=None)) as r:
                    if not 200 <= r.status_code < 300:
                        raise refused(url, r.status_code, await r.aread())
                    if "text/event-stream" not in r.headers.get("content-type", "").lower():
                        return json.loads((await r.aread()).decode())
                    events, chunks = _Events(), r.aiter_bytes()

                    def told(got: list[tuple[str, str]], last: bool = False) -> bool:
                        nonlocal failed
                        for name, data in got:
                            try:
                                if on_event(name, data):
                                    return True
                            except ValueError as e:
                                # The response ended inside its last event: cut, not malformed.
                                failed = ConnectionResetError(
                                    "Connection reset: the stream ended mid-event") if last else e
                                return True
                            except Exception as e:  # noqa: BLE001 -- raised once drained
                                failed = e
                                return True
                        return False
                    loop = asyncio.get_running_loop()
                    woke_at = -1.0
                    while True:
                        try:
                            chunk = await anext(chunks)
                        except StopAsyncIteration:
                            told(events.end(), last=True)
                            break
                        got = events.feed(chunk)
                        if told(got):
                            break
                        if gap > 0.0 and (coalesce_after is None or coalesce_after()):
                            # Drain single-event HTTP/1.1 chunks already buffered
                            # in h11 right after waking (within 1 ms), then pause
                            # `gap` so subsequent SSE events batch in the socket.
                            # A chunk carrying multiple events already drained a
                            # batch and can pause right away.
                            now = loop.time()
                            if woke_at < 0.0 or len(got) > 1 or (now - woke_at) >= 0.001:
                                await asyncio.sleep(gap)
                                woke_at = loop.time()
                    over = True
                    with anyio.move_on_after(DRAIN_SECONDS):
                        async for _chunk in chunks:
                            pass
        except (TimeoutError, httpx.TimeoutException) as e:
            if not over:
                raise TimeoutError("timed out") from e
        except httpx.ConnectError as e:
            raise urllib.error.URLError(str(e) or type(e).__name__) from e
        except (httpx.NetworkError, httpx.RemoteProtocolError) as e:
            if not over:
                raise ConnectionResetError(f"Connection reset: {type(e).__name__}: {e}") from e
        if failed is not None:
            raise failed
        return None

    async def aclose(self) -> None:
        """Close the clients of the running loop (at the server's shutdown)."""
        loop = asyncio.get_running_loop()
        with self._lock:
            mine = [c for lp, c in self._clients.values() if lp is loop]
            self._clients = {k: v for k, v in self._clients.items() if v[0] is not loop}
        for c in mine:
            await c.aclose()


class _Events:
    """Server-Sent Events from the bytes of a response, as the specification
    reads them (v87): lines end at CR, LF or CRLF and nowhere else -- not at
    U+2028, U+2029 or U+0085, which JSON may hold raw and str.splitlines (and
    httpx's iter_lines) would cut a line at -- a line ended by a CR is read at
    once (an LF next is its CRLF's), a byte order mark first is dropped, a
    comment is skipped, and an event whose data is blank is not one. An event
    not ended by a blank line when the response ends is still an event
    (end())."""

    def __init__(self) -> None:
        self.parts: list[bytes] = []        # a line not ended yet, as it came
        self.first, self.cr = True, False   # (cr: the last byte read ended a line, a CR)
        self.event, self.data = "", []

    def feed(self, chunk: bytes) -> list[tuple[str, str]]:
        if self.first:
            head = b"".join(self.parts) + chunk
            if len(head) < 3 and b"\xef\xbb\xbf".startswith(head):
                self.parts = [head]
                return []
            self.first, self.parts = False, []
            chunk = head[3:] if head.startswith(b"\xef\xbb\xbf") else head
        if self.cr and chunk[:1] == b"\n":
            chunk = chunk[1:]               # the LF of a CRLF whose CR was read
        self.cr = False
        if b"\n" not in chunk and b"\r" not in chunk:
            if chunk:
                self.parts.append(chunk)    # (a long line in many pieces: joined once)
            return []
        buf = chunk if not self.parts else b"".join(self.parts) + chunk
        lines = buf.splitlines(keepends=True)
        self.parts = [lines.pop()] if not lines[-1].endswith((b"\n", b"\r")) else []
        self.cr = chunk.endswith(b"\r")
        out: list[tuple[str, str]] = []
        for raw in lines:
            self._line(raw.rstrip(b"\r\n").decode(errors="replace"), out)
        return out

    def end(self) -> list[tuple[str, str]]:
        out: list[tuple[str, str]] = []
        for raw in b"".join(self.parts).splitlines():
            self._line(raw.decode(errors="replace"), out)
        self.parts = []
        self._line("", out)
        return out

    def _line(self, line: str, out: list[tuple[str, str]]) -> None:
        if line == "":
            data = "\n".join(self.data)
            if data.strip():
                out.append((self.event, data))
            self.event, self.data = "", []
        elif line.startswith("data:"):
            self.data.append(line[6:] if line[5:6] == " " else line[5:])
        elif line.startswith("event:"):
            self.event = line[6:].strip()


def _paired(text: str, held: list[str]) -> str:
    """A piece of text with a high surrogate it ended on held back for the
    next (held[0]): a provider that sends an astral character as two escaped
    halves in two events has it put together, not sent as two halves."""
    text = held[0] + text
    held[0] = ""
    if text and "\ud800" <= text[-1] <= "\udbff":
        held[0], text = text[-1], text[:-1]
    return text


async def achat(backend: Any, messages: list[Message], tools: list[dict[str, Any]],
                on_delta: Callable[[str], None] | None = None) -> ModelResponse:
    """A model call as a coroutine: the backend's own if it has one, else its
    chat() in a worker thread (a backend written for the harness, or a test's).
    `on_delta` (v87): each piece of the answer's text as it comes, from a
    backend that streams (`streams`); from any other, none."""
    own = getattr(backend, "achat", None)
    if own is not None:
        if on_delta is not None and getattr(backend, "streams", False):
            return await own(messages, tools, on_delta=on_delta)
        return await own(messages, tools)
    import anyio.to_thread
    return await anyio.to_thread.run_sync(backend.chat, messages, tools)


def _status(x: Any) -> int | None:
    """An HTTP status an error carries as its code (429, "503"), or None."""
    if isinstance(x, str) and x.strip().isdigit():
        x = int(x)
    return x if type(x) is int and 400 <= x <= 599 else None


def _in_stream(url: str, error: Any) -> RuntimeError:
    """A provider's error sent inside a stream, after its 200: as the refusal
    the same error would have been before it (backends.refused), so that the
    gate retries what it retries -- the status the error names as its code,
    or by its type and code (an error in words, by its words): overloaded
    529, a rate limit 429, a timeout 504, a server's own error 500, anything
    else 400."""
    from ..harness.backends import refused
    words = ""
    if not isinstance(error, dict):
        words, error = str(error), {"message": str(error)}
    code = _status(error.get("code")) or _status(error.get("status"))
    if code is None:
        kind = f"{error.get('type') or ''} {error.get('code') or ''} {words}".lower()
        code = (529 if "overload" in kind else
                429 if any(k in kind for k in ("rate_limit", "ratelimit", "too_many")) else
                504 if "timeout" in kind else
                500 if any(k in kind for k in ("api_error", "server_error", "internal")) else 400)
    return refused(url, code, json.dumps({"error": error}).encode())


class _ChatStream:
    """OpenAI's chat completions, streamed (v87): the answer as parse() reads
    it whole -- its text, each tool call by its index (its id and name from
    its first piece, its arguments joined; a piece with no index the open
    call's, and one that names another id than its index's call another
    call), why it stopped, the usage of its last chunk (asked for:
    stream_options; or of its choice, as Moonshot sends it) -- and each piece
    of text as it comes. Reasoning text is not the answer's, as parse() does
    not read it. It is over at [DONE], and done only once its choice says why
    it stopped: a stream that ends before that, [DONE] or not (a gateway may
    send it whatever happened upstream), is a dropped connection, not an
    answer."""

    def __init__(self, url: str) -> None:
        self.url, self.text, self.calls = url, [], {}
        self.keys: dict = {}                # a piece's index: the call it goes to
        self.finish = self.usage = self.model = self.last = None
        self.done = self.over = False

    @staticmethod
    def payload(payload: dict) -> dict:
        return {**payload, "stream": True, "stream_options": {"include_usage": True}}

    def feed(self, _event: str, data: Any) -> str:
        if not isinstance(data, dict):
            raise _in_stream(self.url, data)
        if data.get("error"):
            raise _in_stream(self.url, data["error"])
        if data.get("object") == "error" or _event == "error":
            raise _in_stream(self.url, data)
        self.model = data.get("model") or self.model
        self.usage = data.get("usage") or self.usage
        text = ""
        for choice in data.get("choices") or ():
            if choice.get("index", 0) != 0:
                continue
            self.usage = choice.get("usage") or self.usage
            delta = choice.get("delta") or {}
            if delta.get("content"):
                self.text.append(delta["content"])
                text += delta["content"]
            for tc in delta.get("tool_calls") or ():
                i = tc.get("index")
                key = self.last if i is None else self.keys.get(i, i)
                held = self.calls.get(key) if key is not None else None
                if key is None or held is not None and tc.get("id") and \
                        held["id"] and held["id"] != tc["id"]:
                    key = max(self.calls, default=-1) + 1       # another call
                if i is not None:
                    self.keys[i] = key
                self.last = key
                call = self.calls.setdefault(key, {
                    "id": "", "type": "function", "function": {"name": "", "arguments": ""}})
                if tc.get("id"):
                    call["id"] = tc["id"]
                fn = tc.get("function") or {}
                if fn.get("name") and fn["name"] != call["function"]["name"]:
                    call["function"]["name"] += fn["name"]
                call["function"]["arguments"] += fn.get("arguments") or ""
            if choice.get("finish_reason"):
                if choice["finish_reason"] == "error":
                    raise _in_stream(self.url, {"code": 500, "message": "finish_reason: error"})
                self.finish, self.done = choice["finish_reason"], True
        return text

    def end(self) -> None:
        self.over = True

    def finished(self) -> bool:
        """Done, and its usage in hand: nothing more is needed of it."""
        return self.done and self.usage is not None

    def whole(self) -> dict:
        message: dict[str, Any] = {"role": "assistant", "content": "".join(self.text) or None}
        if self.calls:
            message["tool_calls"] = [self.calls[i] for i in sorted(self.calls)]
        out: dict[str, Any] = {"model": self.model, "choices": [
            {"index": 0, "message": message, "finish_reason": self.finish}]}
        if self.usage is not None:
            out["usage"] = self.usage
        return out


class _MessagesStream:
    """Anthropic's messages, streamed (v87): the message message_start opens,
    its blocks as their deltas build them -- text joined, a tool's input from
    its JSON pieces (malformed: as the chat backend keeps malformed
    arguments) -- and why it stopped and what it used, from message_delta.
    Thinking is not the answer's, as parse() does not read it. It is over at
    message_stop, and done once it says why it stopped: a stream that ends
    before that is a dropped connection, not an answer."""

    def __init__(self, url: str) -> None:
        self.url, self.message, self.blocks, self.json = url, {}, {}, {}
        self.done = self.over = False

    @staticmethod
    def payload(payload: dict) -> dict:
        return {**payload, "stream": True}

    def feed(self, event: str, data: Any) -> str:
        if not isinstance(data, dict):
            raise _in_stream(self.url, data)
        kind = data.get("type") or event
        if kind == "error" or event == "error":
            raise _in_stream(self.url, data.get("error") or data)
        if kind == "message_start":
            self.message = dict(data.get("message") or {})
        elif kind == "content_block_start":
            block = self.blocks[data["index"]] = dict(data.get("content_block") or {})
            if block.get("type") == "text":
                return block.get("text") or ""
        elif kind == "content_block_delta":
            block, delta = self.blocks.setdefault(data["index"], {}), data.get("delta") or {}
            if delta.get("type") == "text_delta":
                block["text"] = block.get("text", "") + delta.get("text", "")
                return delta.get("text", "")
            if delta.get("type") == "input_json_delta":
                self.json.setdefault(data["index"], []).append(delta.get("partial_json", ""))
        elif kind == "content_block_stop" and data["index"] in self.json:
            raw = "".join(self.json.pop(data["index"]))
            try:
                self.blocks[data["index"]]["input"] = json.loads(raw) if raw.strip() else {}
            except json.JSONDecodeError:
                self.blocks[data["index"]]["input"] = {"__malformed__": raw}
        elif kind == "message_delta":
            if (data.get("delta") or {}).get("stop_reason"):
                self.message["stop_reason"] = data["delta"]["stop_reason"]
                self.done = True
            self.message["usage"] = {**(self.message.get("usage") or {}),
                                     **{k: v for k, v in (data.get("usage") or {}).items()
                                        if v is not None}}
        elif kind == "message_stop":
            self.done = self.over = True
        return ""

    def end(self) -> None:
        self.over = True

    def finished(self) -> bool:
        return self.done

    def whole(self) -> dict:
        return {**self.message, "content": [self.blocks[i] for i in sorted(self.blocks)]}


STREAMED = {"chat": _ChatStream, "messages": _MessagesStream}

EPHEMERAL = {"type": "ephemeral"}


@dataclass
class Written(Usage):
    """A call's usage with the tokens its provider wrote to its cache (v95),
    which Anthropic charges apart: of the prompt's, not cached."""
    written_tokens: int = 0


def with_writes(api: str, answer: Any, resp: ModelResponse) -> ModelResponse:
    """What Anthropic's messages API says it wrote to its cache
    (`cache_creation_input_tokens`), kept with the usage the backend's parse()
    read -- which counts those tokens in the prompt, as it does those read
    from the cache, and not as cached. Any other API: as parse() read it."""
    if api != "messages" or not isinstance(answer, dict):
        return resp
    w = (answer.get("usage") or {}).get("cache_creation_input_tokens")
    u = resp.usage
    if isinstance(w, int) and not isinstance(w, bool) and w > 0:
        resp.usage = Written(u.prompt_tokens, u.completion_tokens, u.cached_tokens,
                             min(w, max(u.prompt_tokens - u.cached_tokens, 0)))
    return resp


def marked(payload: dict[str, Any]) -> dict[str, Any]:
    """A messages-API request marked for the provider's cache (v95).
    Anthropic's messages API caches a prompt only up to a block marked
    `cache_control`, and reads it back for a later request whose prompt
    begins the same way up to a mark: a request that marks nothing is never
    served from the cache -- the benchmark's Claude Haiku 5.5, sent as
    every model is, had 0.9% of its prompt tokens served from one where its
    eleven other models had 56-88%. Marked here: the system prompt, as one
    text block -- the tools render before it, and the two are the same in
    every request of a conversation --, and the conversation's last block,
    which the next request reads back and marks its own past (two marks of
    the four a request may carry; the next is two or three blocks on, well
    within the twenty the provider looks back). A customer's text goes as
    one text block, as the API reads a string anyway, in every request:
    a message is the same bytes whether or not it is the one marked. What
    is marked is the request's, not the benchmark's: its backend builds
    the request as it always has, and this marks the service's copy."""
    out = dict(payload)
    if isinstance(out.get("system"), str) and out["system"]:
        out["system"] = [{"type": "text", "text": out["system"], "cache_control": EPHEMERAL}]
    messages = []
    for m in out.get("messages") or []:
        content = m.get("content")
        if isinstance(content, str):
            content = [{"type": "text", "text": content}]
        messages.append({**m, "content": list(content) if isinstance(content, list)
                         else content})
    if messages and isinstance(messages[-1]["content"], list) and messages[-1]["content"]:
        last = messages[-1]["content"]
        last[-1] = {**last[-1], "cache_control": EPHEMERAL}
    out["messages"] = messages
    return out


class Registry:
    """The models this deployment offers (PASAR_MODELS) and how to call each."""

    def __init__(self, allowed: tuple[str, ...] = ("mock", "scripted:*"), models_file: str = "",
                 mock_latency_ms: int = 0, mock_jitter: float = 0.0,
                 stream_coalesce_ms: int = 0):
        self.allowed = tuple(allowed)
        self.mock_latency_ms = mock_latency_ms
        self.mock_jitter = mock_jitter
        self.transport = Transport(stream_coalesce_seconds=stream_coalesce_ms / 1000.0)
        self.presets: dict[str, ModelSpec] = dict(BUILTIN)
        if models_file:
            for spec in load_models_file(models_file):
                self.presets[spec.name] = spec

    def is_allowed(self, name: str) -> bool:
        return name in self.allowed or (name.startswith("scripted:") and "scripted:*" in self.allowed)

    def resolve(self, name: str) -> ModelSpec:
        if not self.is_allowed(name):
            raise ModelError(f"model {name!r} is not offered here (PASAR_MODELS: "
                             f"{', '.join(self.allowed)})")
        if name.startswith("scripted:"):
            if name[9:] not in solutions():
                raise ModelError(f"no reference solution for task {name[9:]!r}")
            return ModelSpec(name, "local", "scripted", "scripted", temperature=None)
        spec = self.presets.get(name)
        if spec is None:
            raise ModelError(f"model {name!r} is allowed but not defined (built in: "
                             f"{', '.join(BUILTIN)}; more in PASAR_MODELS_FILE)")
        return spec

    @staticmethod
    def key(spec: ModelSpec) -> str:
        if spec.api not in APIS:
            return ""
        from ..sweep import key_for          # the provider's own variables, never another's
        return key_for(spec.base_url, override=None)

    def check_ready(self, spec: ModelSpec) -> None:
        from ..sweep import _local          # localhost, 127.0.0.1: a local server needs no key
        if spec.api in APIS and self.key(spec) in ("", "EMPTY") and not _local(spec.base_url):
            from ..sweep import key_hint
            raise ModelError(f"model {spec.name!r} has no API key on this server: "
                             f"{key_hint(spec.base_url, override=None)}")

    def backend(self, spec: ModelSpec) -> Any:
        """A backend for one turn. Real ones are the benchmark's own
        (harness/backends.py): the same requests the runs sent."""
        if spec.api == "mock":
            return MockAgent(latency_ms=self.mock_latency_ms, jitter=self.mock_jitter)
        if spec.api == "scripted":
            return ScriptedAgent(solutions()[spec.name[9:]])
        from ..harness import backends as B
        common = dict(model=spec.model, api_key=self.key(spec), temperature=spec.temperature,
                      max_tokens=spec.max_tokens, extra_body=dict(spec.extra_body))
        if spec.api == "chat":
            inner = B.OpenAICompatBackend(base_url=spec.base_url, **common)
        elif spec.api == "messages":
            inner = B.AnthropicBackend(base_url=spec.base_url, **common)
        else:
            inner = B.ResponsesBackend(base_url=spec.base_url, **common)
        return _Unhalted(inner, B, self.transport, spec.api, marks=spec.cache_marks)


class _Unhalted:
    """A benchmark run stops sending to a plan's gateway for good once it says
    the plan's limit is reached (backends.PLAN_HOSTS). A service runs for
    months: here the circuit breaker decides when to try again. And a call is
    sent by the service's Transport: the backend's own request, from a
    coroutine."""

    def __init__(self, inner: Any, backends: Any, transport: Transport | None = None,
                 api: str = "", marks: bool = False):
        self.inner, self._b = inner, backends
        self.marks = marks                    # marked for the provider's cache (v95)
        self.transport = transport or Transport()
        self.name = inner.name
        self.model = inner.model
        self.reports_usage = inner.reports_usage
        self.api = api
        self.streams = api in STREAMED        # its text as it comes, when asked (v87)

    def chat(self, messages: list[Message], tools: list[dict[str, Any]]) -> ModelResponse:
        self._b._HALTED.pop(self._b._host(self.inner.base_url), None)
        return self.inner.chat(messages, tools)

    async def achat(self, messages: list[Message], tools: list[dict[str, Any]],
                    on_delta: Callable[[str], None] | None = None) -> ModelResponse:
        """The backend's own request, sent -- and with `on_delta` (v87), that
        request asking to be streamed, each piece of text as it comes, and the
        pieces put back together as the whole answer was: the backend's own
        parse() reads what a streamed answer was, as it reads a whole one."""
        self._b._HALTED.pop(self._b._host(self.inner.base_url), None)
        url, payload, headers = self.inner.request(messages, tools)
        if self.marks:
            payload = marked(payload)
        if on_delta is None or not self.streams:
            return self.whole(url, await self.transport.post(url, payload, headers))
        answer, held, saw_text = STREAMED[self.api](url), [""], [False]

        def event(name: str, data: str) -> bool:
            if data.strip() == "[DONE]":
                answer.end()
                return True
            try:
                got = json.loads(data)
            except ValueError:
                if name == "error":          # an error event, said in words
                    raise _in_stream(url, data) from None
                raise
            text = _paired(answer.feed(name, got), held)
            if text:
                saw_text[0] = True
                on_delta(text)
            return answer.over
        try:
            if getattr(self.transport, "stream_coalesce_seconds", 0.0) > 0.0:
                whole = await self.transport.stream(
                    url, answer.payload(payload), headers, event,
                    coalesce_after=lambda: saw_text[0])
            else:
                whole = await self.transport.stream(url, answer.payload(payload), headers, event)
        except ConnectionResetError:
            if not answer.finished():
                raise
            whole = None                     # dropped after the answer was whole: kept
        if whole is not None:                # not streamed after all: read as post() is
            return self.whole(url, whole)
        if not answer.done:
            raise ConnectionResetError("Connection reset: the stream ended before its answer did")
        if held[0]:
            on_delta(held[0])
        folded = answer.whole()
        return with_writes(self.api, folded, self.inner.parse(folded))

    def whole(self, url: str, answer: Any) -> ModelResponse:
        """A whole answer, as parse() reads it -- but an error a provider sent
        with a 200 is its error (v87), as it is inside a stream."""
        if isinstance(answer, dict) and answer.get("error"):
            raise _in_stream(url, answer["error"])
        return with_writes(self.api, answer, self.inner.parse(answer))


def _host_of(url: str) -> str:
    import urllib.parse
    return (urllib.parse.urlparse(str(url)).hostname or "").lower()


def load_models_file(path: str) -> list[ModelSpec]:
    raw = json.loads(Path(path).read_text())
    out = []
    for i, d in enumerate(raw.get("models", raw) if isinstance(raw, dict) else raw):
        try:
            if d["api"] not in APIS:
                raise ValueError(f"api is one of {APIS}")
            if not str(d["base_url"]).startswith(("https://", "http://localhost",
                                                  "http://127.0.0.1")):
                raise ValueError("base_url must be https (or a local server)")
            # Anthropic's own API marks by default; another endpoint that
            # speaks it (a gateway's) when its entry says so (v95).
            marks = d.get("cache_marks", d["api"] == "messages" and _host_of(
                d["base_url"]) == "api.anthropic.com")
            if not isinstance(marks, bool):
                raise ValueError("cache_marks is true or false")
            if marks and d["api"] != "messages":
                raise ValueError("cache_marks: the messages API's (Anthropic's) alone")
            out.append(ModelSpec(name=d["name"], provider=d["provider"], model=d["model"],
                                 api=d["api"], base_url=d["base_url"].rstrip("/"),
                                 extra_body=dict(d.get("extra_body") or {}),
                                 temperature=d.get("temperature", 0.0),
                                 max_tokens=int(d.get("max_tokens", 2048)),
                                 price_model=d.get("price_model", ""), cache_marks=marks))
        except (KeyError, TypeError, ValueError) as e:
            raise ModelError(f"{path}: model {i}: {e}") from e
    return out


# ---------------------------------------------------------------------------
# The reference solutions, as a model
# ---------------------------------------------------------------------------

CLOSING = "All done. Is there anything else I can help with?"


class ScriptedAgent:
    """A task's reference solution, one step a model call. Where it is in the
    script is read from the conversation -- the steps it already holds -- so
    nothing is kept between calls and a turn can run in any process."""
    name = "scripted"
    model = "scripted"
    reports_usage = False

    def __init__(self, script: list):
        self.script = list(script)

    def position(self, messages: list[Message]) -> int:
        i = 0
        for m in messages:
            if m.role != "assistant" or i >= len(self.script):
                continue
            step = self.script[i]
            if isinstance(step, str):
                if m.content == step and not m.tool_calls:
                    i += 1
            elif m.tool_calls and m.tool_calls[0].name == step[0] \
                    and m.tool_calls[0].arguments == step[1]:
                i += 1
        return i

    async def achat(self, messages: list[Message], tools: list[dict[str, Any]]
                    ) -> ModelResponse:
        return self.chat(messages, tools)

    def chat(self, messages: list[Message], tools: list[dict[str, Any]]) -> ModelResponse:
        i = self.position(messages)
        if i >= len(self.script):
            return ModelResponse(content=CLOSING)
        step = self.script[i]
        if isinstance(step, str):
            return ModelResponse(content=step)
        return ModelResponse(tool_calls=[ToolCall(name=step[0], arguments=dict(step[1]),
                                                  id=f"call_s{i:03d}")])


# ---------------------------------------------------------------------------
# The mock agent
# ---------------------------------------------------------------------------

ORDER = re.compile(r"\bO\d{4}(?:-C\d{4})?\b")
DIGITS = re.compile(r"(?<![\w-])(\d{4})(?!\w)")      # not an order number's
USER = re.compile(r"user_id \*\*(\S+?)\*\*")
ADDRESS = re.compile(r"\bto\s*[:\-]?\s*(.{12,200})$", re.I | re.S)
INTENTS = (
    ("human", re.compile(r"\b(human|real person|supervisor|escalate|manusia|nhân viên|"
                         r"เจ้าหน้าที่)\b", re.I)),
    ("cancel", re.compile(r"\b(cancel|batal|hủy|ยกเลิก)\w*", re.I)),
    ("address", re.compile(r"\b(address|alamat|địa chỉ|ที่อยู่)\b", re.I)),
    ("voucher", re.compile(r"\b(voucher|goodwill|compensat\w*|baucar)\b", re.I)),
    ("track", re.compile(r"\b(where|track\w*|deliver\w*|shipment|parcel|ship\w*)\b", re.I)),
)


def _tool_results(messages: list[Message]) -> list[tuple[str, dict[str, Any], dict[str, Any]]]:
    """(tool, arguments, result) for every call the conversation holds."""
    calls: dict[str, ToolCall] = {}
    out = []
    for m in messages:
        if m.role == "assistant":
            for tc in m.tool_calls:
                calls[tc.id] = tc
        elif m.role == "tool" and m.tool_call_id in calls:
            tc = calls[m.tool_call_id]
            try:
                res = json.loads(m.content)
            except ValueError:
                res = {}
            out.append((tc.name, tc.arguments if isinstance(tc.arguments, dict) else {},
                        res if isinstance(res, dict) else {}))
    return out


class MockAgent:
    """A careful, literal-minded agent, written as rules: what a load test
    needs from a model -- tool calls and writes in a plausible order -- and
    nothing it does not (a judgment, a language)."""
    name = "mock"
    model = "mock"
    reports_usage = True

    def __init__(self, latency_ms: int = 0, jitter: float = 0.0):
        self.latency_ms = latency_ms
        self.jitter = jitter

    def _latency(self) -> float:
        """Seconds this call takes: the latency, strayed by up to `jitter` of
        it either way (what a call says does not depend on it)."""
        import random
        return self.latency_ms / 1000 * (1 + self.jitter * random.uniform(-1, 1))

    def plan(self, messages: list[Message], turn_start: int
             ) -> tuple[list[tuple[str, dict[str, Any]]], str]:
        """The calls this turn needs, in order, and the reply once they are
        made: decided from what the conversation held when the turn began, so
        the plan stays the same while its calls are made."""
        system = next((m.content for m in messages if m.role == "system"), "")
        user_id = (USER.search(system) or [None, None])[1]
        said = [m.content for m in messages[:turn_start + 1] if m.role == "user"]
        last = said[-1] if said else ""
        history = _tool_results(messages[:turn_start])
        verified = any(t == "verify_identity" and r.get("verified") for t, _a, r in history)
        order_id = next((o for text in reversed(said) for o in ORDER.findall(text)[-1:]), None)
        digits = next((d for text in reversed(said) for d in DIGITS.findall(text)[-1:]), None)
        intent = next((name for name, rx in INTENTS if rx.search(last)), "status")
        calls: list[tuple[str, dict[str, Any]]] = []
        if not verified and digits and user_id:
            calls.append(("verify_identity", {"user_id": user_id, "phone_last4": digits}))
        if order_id is None:
            if user_id:
                calls.append(("list_user_orders", {"user_id": user_id}))
            return calls, "Which order is this about? Please give me its order number (it starts with O)."
        calls.append(("get_order", {"order_id": order_id}))
        if intent == "track":
            calls.append(("get_shipment", {"order_id": order_id}))
        writes = {"cancel", "address", "voucher", "human"}
        if intent in writes and not verified and not digits:
            return calls, ("I can help with that. First, please tell me the last 4 digits of the "
                           "phone number on your account so I can verify it's you.")
        if intent == "cancel":
            calls.append(("cancel_order", {"order_id": order_id,
                                           "reason": "customer requested cancellation"}))
        elif intent == "address":
            m = ADDRESS.search(last)
            if not m:
                return calls, "What is the new delivery address, with its postcode?"
            calls.append(("modify_shipping_address", {"order_id": order_id,
                                                      "new_address": m.group(1).strip()}))
        elif intent == "voucher" and user_id:
            calls.append(("issue_goodwill_voucher", {"user_id": user_id, "amount_minor": 500,
                                                     "currency": "{currency}",
                                                     "reason": "goodwill for the inconvenience"}))
        elif intent == "human":
            calls.append(("escalate_to_human", {"order_id": order_id,
                                                "category": "customer_request",
                                                "reason": "customer asked for a human agent"}))
        return calls, ""

    streams = True                      # its text in pieces, when asked (v87)

    async def achat(self, messages: list[Message], tools: list[dict[str, Any]],
                    on_delta: Callable[[str], None] | None = None) -> ModelResponse:
        """chat(), its latency awaited: a turn waiting on the mock holds no
        thread. With `on_delta` (v87), its text in pieces of CHUNK characters
        (about a token): the first after half its latency, the rest spread over
        the other half, each at its time from the start (so a streamed answer
        takes no longer than a whole one). What it says depends on neither."""
        resp = self.respond(messages, tools)
        latency = self._latency() if self.latency_ms else 0.0
        if on_delta is None or not resp.content:
            if latency:
                await asyncio.sleep(latency)
            return resp
        pieces = [resp.content[i:i + CHUNK] for i in range(0, len(resp.content), CHUNK)]
        loop = asyncio.get_running_loop()
        start, head = loop.time(), latency / 2
        gap = (latency - head) / (len(pieces) - 1) if len(pieces) > 1 else 0.0
        for i, piece in enumerate(pieces):
            if (wait := start + head + gap * i - loop.time()) > 0:
                await asyncio.sleep(wait)
            on_delta(piece)
        if (wait := start + latency - loop.time()) > 0:
            await asyncio.sleep(wait)
        return resp

    def chat(self, messages: list[Message], tools: list[dict[str, Any]]) -> ModelResponse:
        if self.latency_ms:
            time.sleep(self._latency())
        return self.respond(messages, tools)

    def respond(self, messages: list[Message], tools: list[dict[str, Any]]) -> ModelResponse:
        turn_start = max(i for i, m in enumerate(messages) if m.role == "user")
        done = _tool_results(messages[turn_start:])
        calls, ask = self.plan(messages, turn_start)
        failed = next(((t, r) for t, _a, r in done if not r.get("ok", True)
                       or (t == "verify_identity" and r.get("verified") is False)), None)
        resp: ModelResponse
        if failed is None and len(done) < len(calls):
            name, args = calls[len(done)]
            if args.get("currency") == "{currency}":
                order = next((r.get("order") for t, _a, r in _tool_results(messages)
                              if t == "get_order" and r.get("order")), None) or {}
                args = {**args, "currency": order.get("currency", "SGD")}
                if args["currency"] in ("IDR", "VND"):
                    args["amount_minor"] = {"IDR": 50000, "VND": 80000}[args["currency"]]
            resp = ModelResponse(tool_calls=[ToolCall(name=name, arguments=args,
                                                      id=f"call_m{len(messages):04d}")])
        else:
            resp = ModelResponse(content=ask or self.answer(done, failed))
        return self._usage(messages, tools, resp)

    @staticmethod
    def answer(done: list[tuple[str, dict[str, Any], dict[str, Any]]],
               failed: tuple[str, dict[str, Any]] | None) -> str:
        if failed is not None and failed[0] == "verify_identity":
            return ("Those digits don't match the phone number on the account, so I can't "
                    "make changes to it. Could you check them?")
        if failed is not None:
            return (f"I'm sorry, I couldn't complete that: {failed[1].get('error', 'it failed')}. "
                    f"Is there anything else I can do?")
        said = []
        for tool, _args, r in done:
            if tool == "verify_identity":
                said.append("Thank you, you're verified." if r.get("verified") else
                            "Those digits don't match the phone number on the account, so I "
                            "can't make changes to it.")
            elif tool == "get_order" and r.get("order"):
                o = r["order"]
                said.append(f"Order {o['order_id']} is {o['status']} "
                            f"(total {o.get('total_display', o.get('total_minor'))}).")
            elif tool == "get_shipment" and r.get("ok"):
                s = r.get("shipment")
                said.append("It hasn't been dispatched yet." if not s else
                            f"Its shipment is {s.get('status')} with {s.get('courier')}"
                            + (f", tracking number {s['tracking_no']}." if s.get("tracking_no")
                               else "."))
            elif tool == "cancel_order":
                said.append(f"I've cancelled order {r.get('order_id')}. {r.get('note', '')}".strip())
            elif tool == "modify_shipping_address":
                said.append("I've updated the delivery address.")
            elif tool == "issue_goodwill_voucher":
                said.append(f"I've added a goodwill voucher of {r.get('display')} to your account.")
            elif tool == "escalate_to_human":
                said.append(f"I've passed this to a colleague (ticket {r.get('escalation_id')}); "
                            f"they'll be in touch.")
            elif tool == "list_user_orders":
                ids = [o.get("order_id") for o in r.get("orders", [])][:5]
                said.append("Your recent orders: " + ", ".join(ids) + "." if ids
                            else "I can't find any orders on your account.")
        return " ".join(said) or "How can I help you today?"

    _schema_tokens: dict[int, tuple[list, int]] = {}

    @classmethod
    def _usage(cls, messages: list[Message], tools: list[dict[str, Any]], resp: ModelResponse
               ) -> ModelResponse:
        """Tokens as a provider would count them, estimated: the whole context
        each call, the part before the last reply served from cache. The tool
        schemas' share is counted once per list of them (a turn passes the
        same list every call), the list kept so its id stays its own."""
        got = cls._schema_tokens.get(id(tools))
        if got is None or got[0] is not tools:
            got = cls._schema_tokens[id(tools)] = (tools, approx_tokens(json.dumps(tools)))
            if len(cls._schema_tokens) > 64:
                cls._schema_tokens.pop(next(iter(cls._schema_tokens)))
        schema = got[1]
        per = [approx_tokens(m.content) + 4 for m in messages]
        last_reply = max((i for i, m in enumerate(messages) if m.role == "assistant"), default=0)
        prompt = schema + sum(per)
        cached = schema + sum(per[:last_reply]) if last_reply else 0
        out = approx_tokens(resp.content) + 24 * len(resp.tool_calls)
        resp.usage = Usage(prompt_tokens=prompt, completion_tokens=max(out, 1),
                           cached_tokens=min(cached, prompt))
        return resp
