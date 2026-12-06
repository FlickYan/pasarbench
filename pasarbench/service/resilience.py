"""
What stands between the service and a model provider, and between a tenant
and the service.

A model call is the slow, failing, rate-limited part of every turn: seconds
long, billed by the token, and refused with 429s or 503s when the provider is
busy (the OpenCode Go runs met both, RUNBOOK 1s). Each provider gets a gate:

    a concurrency limit   at most N calls in flight to it from this process;
                          a turn that cannot get a slot within the timeout is
                          told the service is busy (503, Retry-After) instead of
                          queueing without bound -- backpressure
    retries               a transient failure (429, 5xx, a timeout, a reset
                          connection) is tried again, up to three attempts,
                          after an exponentially growing, fully jittered wait,
                          so that many turns that failed together do not all
                          come back together
    a circuit breaker     after five failures in a row the provider is not
                          called for 30 seconds; turns fail fast instead of
                          each waiting out its own timeouts; then one trial
                          call decides whether it closes again

And each tenant gets a token bucket on its requests (app.py): a burst, then a
steady rate; past it, 429 with Retry-After.

What is here is one process's. Since v82 a deployment of several processes
shares them through its database (limits.py): each process takes its share
of a provider's limit (`Gates.resize`), a tenant has one bucket for all of
them (limits.SharedRate), and a breaker that opens in one opens in every
other (`CircuitBreaker.hold`). PASAR_LIMITS=process keeps them all a
process's own, as before.

A turn is a coroutine (v81): its model calls go through the gate as
coroutines (`ProviderGate.acall`), waiting on its limit without holding a
thread; a thread can still call it (`ProviderGate.call`), and both count
against the one limit.
"""

from __future__ import annotations

import asyncio
import logging
import random
import re
import threading
import time
from collections import deque
from dataclasses import dataclass, field
from typing import Any, Awaitable, Callable, TypeVar

T = TypeVar("T")
log = logging.getLogger("pasar.resilience")

# What a provider's failure says when trying again may work. The backends
# raise RuntimeError("HTTP 503 from ...") and urllib's own errors.
TRANSIENT = re.compile(
    r"HTTP (408|409|425|429|500|502|503|504|529)\b|timed? ?out|Timeout|temporarily|"
    r"Connection (reset|refused|aborted)|Remote end closed|EOF occurred|"
    r"Temporary failure in name resolution|URLError", re.I)


class Overloaded(Exception):
    """No slot to the provider within the timeout: the caller should back off."""

    def __init__(self, provider: str, retry_after: float):
        super().__init__(f"model provider {provider!r} is at its concurrency limit")
        self.provider = provider
        self.retry_after = retry_after


class CircuitOpen(Exception):
    def __init__(self, provider: str, retry_after: float):
        super().__init__(f"model provider {provider!r} is failing; not called for "
                         f"{retry_after:.0f}s")
        self.provider = provider
        self.retry_after = retry_after


def is_transient(exc: BaseException) -> bool:
    return bool(TRANSIENT.search(f"{type(exc).__name__}: {exc}"))


def backoff(attempt: int, base: float = 0.5, cap: float = 8.0,
            rand: Callable[[], float] = random.random) -> float:
    """Full jitter: a wait drawn uniformly from [0, min(cap, base * 2^n))."""
    return rand() * min(cap, base * (2 ** attempt))


def retry(fn: Callable[[], T], *, attempts: int = 3, base: float = 0.5, cap: float = 8.0,
          sleep: Callable[[float], None] = time.sleep,
          rand: Callable[[], float] = random.random,
          on_retry: Callable[[int, BaseException, float], None] | None = None) -> T:
    """fn(), tried again after a transient failure; anything else raises at once."""
    for attempt in range(attempts):
        try:
            return fn()
        except Exception as e:  # noqa: BLE001
            if attempt == attempts - 1 or not is_transient(e):
                raise
            wait = backoff(attempt, base, cap, rand)
            if on_retry is not None:
                on_retry(attempt + 1, e, wait)
            sleep(wait)
    raise AssertionError("unreachable")


async def aretry(fn: Callable[[], Awaitable[T]], *, attempts: int = 3, base: float = 0.5,
                 cap: float = 8.0, sleep: Callable[[float], Awaitable[Any]] = asyncio.sleep,
                 rand: Callable[[], float] = random.random,
                 on_retry: Callable[[int, BaseException, float], None] | None = None) -> T:
    """retry(), for a coroutine: the waits are awaited, holding no thread."""
    for attempt in range(attempts):
        try:
            return await fn()
        except Exception as e:  # noqa: BLE001
            if attempt == attempts - 1 or not is_transient(e):
                raise
            wait = backoff(attempt, base, cap, rand)
            if on_retry is not None:
                on_retry(attempt + 1, e, wait)
            await sleep(wait)
    raise AssertionError("unreachable")


class Slots:
    """A counting semaphore that threads and coroutines share, one limit for
    both, on any number of event loops. A thread waits on a condition; a
    coroutine on a future of its own loop, which a release wakes from any
    thread. A woken waiter takes a slot only if one is still free, so a slot
    is never lost to a waiter that gave up."""

    def __init__(self, n: int):
        self.n = n
        self._free = n
        self._cond = threading.Condition(threading.Lock())
        self._waiters: deque[tuple[asyncio.AbstractEventLoop, asyncio.Future]] = deque()

    def acquire(self, timeout: float) -> bool:
        with self._cond:
            if not self._cond.wait_for(lambda: self._free > 0, timeout):
                return False
            self._free -= 1
            return True

    async def aacquire(self, timeout: float) -> bool:
        loop = asyncio.get_running_loop()
        deadline = loop.time() + timeout
        while True:
            with self._cond:
                if self._free > 0:
                    self._free -= 1
                    return True
                fut = loop.create_future()
                self._waiters.append((loop, fut))
            left = deadline - loop.time()
            try:
                if left <= 0:
                    raise asyncio.TimeoutError
                await asyncio.wait_for(fut, left)
            except asyncio.TimeoutError:
                with self._cond:
                    self._forget(fut)
                    if self._free > 0:          # freed as the wait ran out
                        self._free -= 1
                        return True
                return False
            except BaseException:               # cancelled: no slot taken, none owed
                with self._cond:
                    self._forget(fut)
                    if self._free > 0:          # a wake meant for this one: the next's
                        self._wake_next()
                raise

    def release(self) -> None:
        with self._cond:
            self._free += 1
            self._cond.notify()
            self._wake_next()

    def resize(self, n: int) -> None:
        """Change the limit to `n` (v82: a process's share of a deployment's
        limit moves as processes join and leave). Growing wakes as many
        waiters; shrinking takes nothing away from a holder -- the slots in
        use past the new limit end as their holders release them, and until
        then no one else gets one."""
        with self._cond:
            grow = n - self.n
            self.n = n
            self._free += grow
            if grow > 0:
                self._cond.notify(grow)
                for _ in range(grow):
                    self._wake_next()

    def _wake_next(self) -> None:
        """Wake the first coroutine still waiting (under the lock)."""
        while self._waiters:
            loop, fut = self._waiters.popleft()
            if fut.done():
                continue
            try:
                loop.call_soon_threadsafe(_wake, fut)
            except RuntimeError:                # its loop has closed: the next one
                continue
            return

    @property
    def free(self) -> int:
        return self._free

    def _forget(self, fut: asyncio.Future) -> None:
        for i, (_l, f) in enumerate(self._waiters):
            if f is fut:
                del self._waiters[i]
                return


def _wake(fut: asyncio.Future) -> None:
    if not fut.done():
        fut.set_result(None)


@dataclass
class CircuitBreaker:
    """Closed until `threshold` failures in a row; open for `reset_s`; then
    half-open: one call is let through, and its outcome closes or re-opens it.

    `on_open(seconds)` is told when it opens -- from closed, or again from
    half-open -- and not when a call in flight fails after: a deployment tells
    its other processes (limits.py), which `hold` theirs open as long."""
    threshold: int = 5
    reset_s: float = 30.0
    clock: Callable[[], float] = time.monotonic
    failures: int = 0
    opened_at: float | None = None
    trial: bool = False
    on_open: Callable[[float], None] | None = None
    _lock: threading.Lock = field(default_factory=threading.Lock)

    @property
    def state(self) -> str:
        with self._lock:
            return self._state()

    def _state(self) -> str:
        if self.opened_at is None:
            return "closed"
        return "half_open" if self.clock() - self.opened_at >= self.reset_s else "open"

    def allow(self) -> float | None:
        """None if the call may go; else seconds until it might."""
        with self._lock:
            st = self._state()
            if st == "closed":
                return None
            if st == "half_open" and not self.trial:
                self.trial = True
                return None
            return self._left()

    def _left(self) -> float:
        return max(0.0, self.reset_s - (self.clock() - (self.opened_at or 0.0))) or 1.0

    def blocked(self) -> float | None:
        """Seconds until a call may go if the breaker is open, else None --
        asking changes nothing (a call about to try again asks: v82)."""
        with self._lock:
            return self._left() if self._state() == "open" else None

    def record(self, ok: bool) -> None:
        opened = False
        with self._lock:
            self.trial = False
            if ok:
                self.failures = 0
                self.opened_at = None
            else:
                self.failures += 1
                was = self._state()
                if self.failures >= self.threshold or self.opened_at is not None:
                    self.opened_at = self.clock()
                    opened = was != "open"
        if opened and self.on_open is not None:
            self.on_open(self.reset_s)

    def hold(self, seconds: float) -> bool:
        """Open for `seconds` from now, as another process's breaker is (v82):
        no call goes until then, and then one trial, as after an opening of its
        own. An opening of its own that lasts longer stays. True if it
        changed anything."""
        with self._lock:
            until = self.clock() + seconds
            if self.opened_at is not None and self.opened_at + self.reset_s >= until:
                return False
            self.opened_at = until - self.reset_s
            self.trial = False
            return True


class ProviderGate:
    """One provider's limit, retries and breaker, shared by every turn in the
    process that calls it."""

    def __init__(self, name: str, concurrency: int = 16, acquire_timeout: float = 30.0,
                 attempts: int = 3, breaker: CircuitBreaker | None = None,
                 sleep: Callable[[float], None] = time.sleep):
        self.name = name
        self.concurrency = concurrency
        self.acquire_timeout = acquire_timeout
        self.attempts = attempts
        self.breaker = breaker or CircuitBreaker()
        self._slots = Slots(concurrency)
        self._sleep = sleep
        # A coroutine waits out a backoff with asyncio.sleep -- unless a test
        # gave its own sleep, which is called as given.
        self._asleep: Callable[[float], Awaitable[Any]] = (
            asyncio.sleep if sleep is time.sleep else _awaited(sleep))
        self._lock = threading.Lock()
        self.in_flight = 0
        self.retries = 0

    def resize(self, n: int) -> None:
        """This process's share of the provider's limit, now `n` (v82)."""
        self.concurrency = n
        self._slots.resize(n)

    def _counted(self, _attempt: int, _e: BaseException, _w: float) -> None:
        with self._lock:
            self.retries += 1

    def _unless_open(self) -> None:
        """Before every attempt: not while the breaker is open -- opened by
        other calls' failures while this one waited for its slot or its
        backoff, here or (v82) in another process. Nothing would answer it.
        (A trial call finds it half-open, and goes.)"""
        wait = self.breaker.blocked()
        if wait is not None:
            raise CircuitOpen(self.name, wait)

    def _attempts(self, fn: Callable[[], T]) -> Callable[[], T]:
        def attempt() -> T:
            self._unless_open()
            return fn()
        return attempt

    def _aattempts(self, fn: Callable[[], Awaitable[T]]) -> Callable[[], Awaitable[T]]:
        async def attempt() -> T:
            self._unless_open()
            return await fn()
        return attempt

    def _start(self) -> None:
        wait = self.breaker.allow()
        if wait is not None:
            raise CircuitOpen(self.name, wait)

    def _overloaded(self) -> Overloaded:
        return Overloaded(self.name, retry_after=max(1.0, self.acquire_timeout / 4))

    def call(self, fn: Callable[[], T]) -> T:
        self._start()
        if not self._slots.acquire(self.acquire_timeout):
            raise self._overloaded()
        with self._lock:
            self.in_flight += 1
        try:
            out = retry(self._attempts(fn), attempts=self.attempts, sleep=self._sleep,
                        on_retry=self._counted)
        except CircuitOpen:
            raise                       # stopped by the breaker: not the provider's failure
        except Exception:
            self.breaker.record(False)
            raise
        else:
            self.breaker.record(True)
            return out
        finally:
            with self._lock:
                self.in_flight -= 1
            self._slots.release()

    async def acall(self, fn: Callable[[], Awaitable[T]]) -> T:
        """call(), for a coroutine: the slot, the retries and their waits
        awaited, no thread held."""
        self._start()
        if not await self._slots.aacquire(self.acquire_timeout):
            raise self._overloaded()
        with self._lock:
            self.in_flight += 1
        try:
            out = await aretry(self._aattempts(fn), attempts=self.attempts, sleep=self._asleep,
                               on_retry=self._counted)
        except CircuitOpen:
            raise                       # stopped by the breaker: not the provider's failure
        except Exception:
            self.breaker.record(False)
            raise
        else:
            self.breaker.record(True)
            return out
        finally:
            with self._lock:
                self.in_flight -= 1
            self._slots.release()


def _awaited(sleep: Callable[[float], None]) -> Callable[[float], Awaitable[None]]:
    async def asleep(seconds: float) -> None:
        sleep(seconds)
    return asleep


class Gates:
    """The process's gates, one per provider, made on first use.

    `concurrency` is the process's share of each provider's limit -- all of
    it, unless a deployment shares it out (`resize`, limits.py) -- and
    `on_open(provider, seconds)`, if set, is told when a breaker here opens."""

    def __init__(self, concurrency: int = 16, acquire_timeout: float = 30.0,
                 sleep: Callable[[float], None] = time.sleep,
                 breaker: Callable[[], CircuitBreaker] = CircuitBreaker):
        self.concurrency = concurrency
        self.acquire_timeout = acquire_timeout
        self.on_open: Callable[[str, float], None] | None = None
        self._sleep = sleep
        self._breaker = breaker
        self._gates: dict[str, ProviderGate] = {}
        self._lock = threading.Lock()

    def get(self, provider: str) -> ProviderGate:
        with self._lock:
            g = self._gates.get(provider)
            if g is None:
                b = self._breaker()
                b.on_open = lambda seconds, name=provider: self._opened(name, seconds)
                g = self._gates[provider] = ProviderGate(
                    provider, self.concurrency, self.acquire_timeout,
                    breaker=b, sleep=self._sleep)
            return g

    def _opened(self, provider: str, seconds: float) -> None:
        log.warning(f"model provider {provider!r}: its breaker opened here, after its "
                    f"calls failed; not called for {seconds:.0f}s")
        hook = self.on_open
        if hook is None:
            return
        try:
            hook(provider, seconds)
        except Exception:  # noqa: BLE001 -- telling the others never fails the call
            pass

    def resize(self, n: int) -> None:
        """Every provider's limit here, now `n`: this process's share (v82)."""
        with self._lock:
            self.concurrency = n
            gates = list(self._gates.values())
        for g in gates:
            g.resize(n)

    def snapshot(self) -> dict[str, Any]:
        with self._lock:
            return {n: {"in_flight": g.in_flight, "concurrency": g.concurrency,
                        "retries": g.retries, "breaker": g.breaker.state}
                    for n, g in self._gates.items()}


class TokenBucket:
    """`rate` requests a second on average, `burst` at once."""

    def __init__(self, rate: float, burst: int, clock: Callable[[], float] = time.monotonic):
        self.rate = rate
        self.burst = burst
        self.clock = clock
        self.tokens = float(burst)
        self.at = clock()
        self._lock = threading.Lock()

    def take(self, keep: int = 0) -> float | None:
        """None if allowed; else seconds until a token is free. `keep`: as
        many more left in the bucket (v90: a tenant's reserve for its key)."""
        with self._lock:
            now = self.clock()
            self.tokens = min(self.burst, self.tokens + (now - self.at) * self.rate)
            self.at = now
            if self.tokens >= 1 + keep:
                self.tokens -= 1
                return None
            return (1 + keep - self.tokens) / self.rate if self.rate > 0 else 60.0


class TenantLimits:
    """A bucket a name -- a tenant, or a customer's (v90) -- in this
    process. Past KEPT names, a new one first forgets every bucket that has
    refilled, as it would stand: a customer seen once is not kept for the
    life of the process. Those still spending are kept, and the next look
    waits until there are twice as many: a look a name, not a look a take.
    A bucket is taken under the lock, so that one forgotten is never one
    a take spends."""

    KEPT = 10_000

    def __init__(self, rate: float, burst: int):
        self.rate, self.burst = rate, burst
        self._buckets: dict[str, TokenBucket] = {}
        self._lock = threading.Lock()
        self._grown = 0                         # past KEPT: the next look at this many

    def take(self, tenant_id: str, keep: int = 0) -> float | None:
        with self._lock:
            b = self._buckets.get(tenant_id)
            if b is None:
                if len(self._buckets) >= max(self.KEPT, self._grown):
                    self._forget_full()
                    self._grown = 2 * len(self._buckets)
                b = self._buckets[tenant_id] = TokenBucket(self.rate, self.burst)
            return b.take(keep)

    def known(self, name: str) -> float | None:
        """The seconds until `name`'s bucket would admit one, taking nothing;
        None if it would now."""
        with self._lock:
            b = self._buckets.get(name)
        if b is None:
            return None
        with b._lock:
            held = min(b.burst, b.tokens + (b.clock() - b.at) * b.rate)
        if held >= 1:
            return None
        return (1 - held) / b.rate if b.rate > 0 else 60.0

    @staticmethod
    def asks() -> bool:
        """Never the database: see limits.SharedRate.asks."""
        return False

    def _forget_full(self) -> None:
        for name, b in list(self._buckets.items()):
            if b.tokens + (b.clock() - b.at) * b.rate >= b.burst:
                del self._buckets[name]
