"""Outbound connections: kept for reuse, and written down when one is opened
(``brain-voice-warm-path`` FR-001-FR-004, FR-022, FR-023).

**Kept.** httpx drops an idle connection after 5 s unless told otherwise, and the OpenAI SDK's own
client keeps that default. Push-to-talk turns are usually further apart than 5 s, so nearly every
voice turn opened a new connection to the model provider, TLS handshake and all, before the model
heard a word. Every httpx client the brain builds to the model provider or to squoot_be is built
here (:func:`async_client`, :func:`sync_client`), and keeps an idle connection for
``Settings.outbound_keepalive_seconds``: 90 s by default, 60-120 s allowed. There is one client per
destination per process (FR-004), so the connection one caller's turn opened is the next caller's
to reuse. It holds no caller state between requests: every request carries its own credential
(INV-002).

A connection the far end has already closed is not an error (FR-003). httpcore checks an idle
connection before it reuses one, and opens a new connection when the old one has been closed.

Keeping connections also takes reading each streamed reply to its end. The OpenAI SDK stops reading
a streamed reply at its ``[DONE]`` event and closes the response. httpcore has not yet seen the end
of the body at that point (the terminal chunk, or the end of a sized body), and a connection closed
mid-body is discarded rather than pooled. So every streamed model reply opened a new connection for
the next one, however long idle connections were kept. On close, a response the client began
reading is read to its end first, for at most :data:`_DRAIN_SECONDS` (:class:`_DrainOnClose`). A
provider finishes its body right after ``[DONE]``, so this costs a turn nothing. A body that does
not finish in that time is closed as before.

**Written down (FR-022).** Each new connection is one application-log line naming its destination
class: ``model:fast`` or ``model:deep`` (``model`` alone for a model call outside a turn's tier, such
as a conversation title), or ``squoot_be``. A reused connection writes nothing, so "did this turn
reuse its connections" reads as "did it write a line". httpx reports its connection work through
httpcore's per-request ``trace`` extension, which a request hook sets here. The bedrock-runtime
surface's boto3 client reports it through urllib3's own pool log instead
(:func:`record_runtime_connections`).

**Per turn (FR-023).** A turn's pre-model time is the time from its request's arrival to its first
model request being on the wire, setup included. It is one line when the turn ends, beside whether
that first request reused a connection or opened one (:func:`turn_timing`). On httpx surfaces the
moment is the request's headers written, after any connection setup. On bedrock-runtime it is
botocore's ``before-send``, which comes just before urllib3 sets up a connection. So there the time
excludes the setup itself, but whether it happened is still recorded.

Every record carries ids, enums, counts and durations only (INV-007): never a URL path, a header, a
body, or anything a caller said.
"""

from __future__ import annotations

import asyncio
import contextvars
import logging
import time
from collections.abc import AsyncIterator, Awaitable, Callable, Iterator
from contextlib import contextmanager
from dataclasses import dataclass
from typing import Any, Literal

import httpx

__all__ = [
    "Destination",
    "TurnTiming",
    "async_client",
    "connection_limits",
    "model_tier",
    "record_runtime_connections",
    "sync_client",
    "turn_timing",
]

logger = logging.getLogger(__name__)

Destination = Literal["model", "squoot_be"]

# The OpenAI SDK's own pool sizes (`openai._constants.DEFAULT_CONNECTION_LIMITS`), kept as they
# were: only the idle expiry changes.
_MAX_CONNECTIONS = 1000
_MAX_KEEPALIVE_CONNECTIONS = 100

# How long closing a half-read response may spend reading the rest of it, so its connection is
# pooled rather than dropped. A provider's body ends right after its last event; this only bounds
# one that does not.
_DRAIN_SECONDS = 0.1

# The tier a model call is made for, set around the call (:func:`model_tier`) so the connection it
# opens is named for its tier even when both tiers share one client (same model, same provider).
_TIER: contextvars.ContextVar[str | None] = contextvars.ContextVar(
    "concierge_model_tier", default=None
)
# The turn being served, set for the length of its run (:func:`turn_timing`). Visible to the model
# calls the run makes: LangGraph's tasks and LangChain's executor threads copy the context they
# were started in.
_TURN: contextvars.ContextVar[TurnTiming | None] = contextvars.ContextVar(
    "concierge_turn_timing", default=None
)


def connection_limits(keepalive_seconds: float) -> httpx.Limits:
    """The pool limits of every brain client: the SDK's sizes, with an idle connection kept for
    ``keepalive_seconds`` (``Settings.outbound_keepalive_seconds``)."""
    return httpx.Limits(
        max_connections=_MAX_CONNECTIONS,
        max_keepalive_connections=_MAX_KEEPALIVE_CONNECTIONS,
        keepalive_expiry=keepalive_seconds,
    )


def async_client(
    destination: Destination, keepalive_seconds: float, **kwargs: Any
) -> httpx.AsyncClient:
    """An ``httpx.AsyncClient`` to ``destination`` that keeps idle connections and records the ones
    it opens. ``kwargs`` are the client's own (auth, timeout); a pool and hooks are set here."""
    return httpx.AsyncClient(
        limits=connection_limits(keepalive_seconds),
        event_hooks={
            "request": [_async_request_hook(destination)],
            "response": [_drain_on_close],
        },
        **kwargs,
    )


def sync_client(destination: Destination, keepalive_seconds: float, **kwargs: Any) -> httpx.Client:
    """The blocking twin of :func:`async_client`, for the SDK's synchronous calls. No drain: no
    turn makes a synchronous call."""
    return httpx.Client(
        limits=connection_limits(keepalive_seconds),
        event_hooks={"request": [_sync_request_hook(destination)]},
        **kwargs,
    )


@contextmanager
def model_tier(tier: str) -> Iterator[None]:
    """Name the model calls made inside this block for ``tier`` (``fast`` or ``deep``)."""
    token = _TIER.set(str(tier))
    try:
        yield
    finally:
        _TIER.reset(token)


@dataclass
class TurnTiming:
    """One turn's path to its first model request (FR-023). ``received_at`` is ``time.monotonic()``
    at the request's arrival; the first model request sets the rest, and later ones change nothing.
    """

    turn_id: str
    received_at: float
    pre_model_ms: int | None = None
    first_model_connection: Literal["none", "reused", "opened"] = "none"
    # bedrock-runtime only: the first request was sent and has not been followed by a second, so
    # a connection urllib3 starts now was started for it.
    _runtime_first_in_flight: bool = False

    def model_request_sent(self, *, opened: bool) -> None:
        """A model request's headers are on the wire; ``opened`` says it set up a connection."""
        if self.pre_model_ms is not None:
            return
        self.pre_model_ms = _elapsed_ms(self.received_at)
        self.first_model_connection = "opened" if opened else "reused"

    def runtime_request_sent(self) -> None:
        """bedrock-runtime: botocore is about to hand a model request to urllib3."""
        if self.pre_model_ms is not None:
            self._runtime_first_in_flight = False
            return
        self.pre_model_ms = _elapsed_ms(self.received_at)
        self.first_model_connection = "reused"
        self._runtime_first_in_flight = True

    def runtime_connection_opened(self) -> None:
        """bedrock-runtime: urllib3 started a new connection for the request in flight."""
        if self._runtime_first_in_flight:
            self.first_model_connection = "opened"


@contextmanager
def turn_timing(turn_id: str, received_at: float) -> Iterator[TurnTiming]:
    """Time the turn run inside this block, and write its one record when the block ends.

    A turn that made no model request (a stale card tap, a re-stated gate) is recorded with no
    pre-model time and ``first_model_connection=none``.
    """
    timing = TurnTiming(turn_id=turn_id, received_at=received_at)
    token = _TURN.set(timing)
    try:
        yield timing
    finally:
        try:
            _TURN.reset(token)
        except ValueError:
            # Closed from another context (an async generator's finalizer): nothing of ours is set
            # there to undo.
            pass
        logger.info(
            "turn pre-model turn=%s pre_model_ms=%s first_model_connection=%s",
            timing.turn_id,
            "-" if timing.pre_model_ms is None else timing.pre_model_ms,
            timing.first_model_connection,
        )


def _elapsed_ms(since: float) -> int:
    return max(0, round((time.monotonic() - since) * 1000))


def _label(destination: Destination) -> str:
    if destination != "model":
        return destination
    tier = _TIER.get()
    return f"model:{tier}" if tier else "model"


def _connection_opened(label: str) -> None:
    logger.info("outbound connection opened destination=%s", label)


def _async_request_hook(destination: Destination) -> Callable[[httpx.Request], Awaitable[None]]:
    async def hook(request: httpx.Request) -> None:
        # Resolved once, as the request starts: the request is one tier's and one turn's.
        label = _label(destination)
        timing = _TURN.get() if destination == "model" else None
        upstream = request.extensions.get("trace")
        opened = False

        async def trace(event: str, info: dict[str, Any]) -> None:
            nonlocal opened
            if upstream is not None:
                await upstream(event, info)
            if event == "connection.connect_tcp.started":
                opened = True
            elif event == "connection.connect_tcp.complete":
                _connection_opened(label)
            elif timing is not None and event.endswith(".send_request_headers.complete"):
                timing.model_request_sent(opened=opened)

        request.extensions["trace"] = trace

    return hook


async def _drain_on_close(response: httpx.Response) -> None:
    """Response hook: run before the body is read, so the body can be read through the wrapper."""
    if isinstance(response.stream, httpx.AsyncByteStream):
        response.stream = _DrainOnClose(response.stream)


class _DrainOnClose(httpx.AsyncByteStream):
    """A response body that, when closed part-way through, reads its remainder first.

    Closed with its body read to the end, httpcore returns the connection to the pool; closed
    mid-body, it drops the connection. Only a body its reader began is drained (a reader that never
    started is not waiting on it), and only for :data:`_DRAIN_SECONDS`.
    """

    def __init__(self, stream: httpx.AsyncByteStream) -> None:
        self._stream = stream
        self._chunks: AsyncIterator[bytes] | None = None

    async def __aiter__(self) -> AsyncIterator[bytes]:
        self._chunks = self._stream.__aiter__()
        async for chunk in self._chunks:
            yield chunk

    async def aclose(self) -> None:
        if self._chunks is not None:
            try:
                async with asyncio.timeout(_DRAIN_SECONDS):
                    async for _ in self._chunks:
                        pass
            except Exception:  # noqa: BLE001, S110 - a body that will not end is closed as before
                pass
        await self._stream.aclose()


def _sync_request_hook(destination: Destination) -> Callable[[httpx.Request], None]:
    def hook(request: httpx.Request) -> None:
        label = _label(destination)
        timing = _TURN.get() if destination == "model" else None
        upstream = request.extensions.get("trace")
        opened = False

        def trace(event: str, info: dict[str, Any]) -> None:
            nonlocal opened
            if upstream is not None:
                upstream(event, info)
            if event == "connection.connect_tcp.started":
                opened = True
            elif event == "connection.connect_tcp.complete":
                _connection_opened(label)
            elif timing is not None and event.endswith(".send_request_headers.complete"):
                timing.model_request_sent(opened=opened)

        request.extensions["trace"] = trace

    return hook


# --- bedrock-runtime (boto3 over urllib3) -------------------------------------------------------

_POOL_LOGGER = "urllib3.connectionpool"
# urllib3 logs this, at DEBUG, each time a pool starts a new connection (`_new_conn`).
_NEW_CONNECTION = "Starting new HTTP"


class _PoolLog(logging.Filter):
    """Reads urllib3's "Starting new HTTPS connection" line for a model call, and lets through
    exactly what the pool logger let through before.

    That line is DEBUG, so the logger is lowered to DEBUG to see it at all. Everything below the
    level the logger had (or inherited) before is then dropped here: no new line reaches a handler.
    """

    def __init__(self, level: int) -> None:
        super().__init__()
        self._level = level

    def filter(self, record: logging.LogRecord) -> bool:
        if record.levelno == logging.DEBUG and str(record.msg).startswith(_NEW_CONNECTION):
            tier = _TIER.get()
            if tier is not None:
                _connection_opened(f"model:{tier}")
                timing = _TURN.get()
                if timing is not None:
                    timing.runtime_connection_opened()
        level = self._level or logging.getLogger("urllib3").getEffectiveLevel()
        return record.levelno >= level


def record_runtime_connections(client: Any) -> None:
    """Record the connections a bedrock-runtime boto3 ``client`` opens, and its turns' first
    request (FR-022, FR-023). Called once per client, where it is built."""
    pool_log = logging.getLogger(_POOL_LOGGER)
    if not any(isinstance(f, _PoolLog) for f in pool_log.filters):
        pool_log.addFilter(_PoolLog(pool_log.level))
        pool_log.setLevel(logging.DEBUG)
    client.meta.events.register("before-send.bedrock-runtime", _runtime_before_send)


def _runtime_before_send(**_kwargs: Any) -> None:
    # Must return None: a before-send handler that returns a value replaces the response.
    timing = _TURN.get()
    if timing is not None and _TIER.get() is not None:
        timing.runtime_request_sent()
