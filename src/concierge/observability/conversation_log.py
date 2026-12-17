"""The conversation log — the one place the conversation itself is written down
(``concierge-pii-egress-controls`` FR-014…FR-020, amended 2026-10-07).

What it holds: the caller's words, the assistant's words, and every tool call with its arguments
and result, verbatim, for debugging and for curating evals. Where: a dedicated CloudWatch Logs log
group (``Settings.conversation_log_group``) that squoot_IaC provisions encrypted, with retention of
30 days or less and its own access policy (FR-015). Nowhere else: application logs and Langfuse
stay exactly as ``observability/logging.py`` and ``observability/masking.py`` leave them (FR-018),
and nothing in this module writes a record's content to the application log — only counts and ids.

Schema v1, one flat JSON object per log event, so Logs Insights can query it field by field::

    {"v": 1, "ts": "2026-10-07T09:14:03.120Z", "service": "voice"|"agents",
     "channel": "voice"|"text", "session_id": "...", "call_id": "...", "thread_id": "...",
     "user_id": "...", "turn_id": "...", "seq": 7,
     "event": "session_start"|"user_turn"|"assistant_turn"|"tool_call"|"tool_result"|"session_end"
              | <a call-flow event>,
     "text": "...", "tool": "...", "tool_call_id": "...", "args": {...}, "result": ...}

``thread_id``, ``user_id`` and ``turn_id`` appear when the writer knows them; ``text`` on a turn;
``tool``, ``tool_call_id`` and ``args`` on a call; ``tool``, ``tool_call_id`` and ``result`` on its
result. ``call_id`` is the one id both services stamp on a voice call (the session id when no call
was named), and ``seq`` counts that call's records in the order they happened. Each conversation
gets its own stream, ``<service>/<YYYY-MM-DD>/<session id>`` (FR-020).

**Call-flow events** (``observability/call_flow.py`` holds the catalog) are the steps of a call — a
press, a barge-in, a gate verdict, a hold committed — rather than its words. Each also goes to the
application log as one ``call_flow event=… service=… call_id=… seq=…`` line carrying only ids,
counts and enums (:meth:`ConversationRecorder.flow`), so a call can be followed there even with the
conversation log off.

**Best-effort, never in the way (FR-017).** A record is encoded and put on a bounded queue; a
background thread batches the queue into ``PutLogEvents`` calls, so nothing on a call's or turn's
path waits on AWS. Nothing here raises into a caller: a full queue, a failed call, or a record that
cannot be encoded is dropped and counted, and the count is logged at most once a minute. The
service only ever creates streams and puts events — the group and its retention are the
infrastructure's, and the task role is granted nothing more.

**Switched off underneath a running task.** squoot_IaC's kill switch (``conversation_log_enabled``)
removes the task role's write grants at apply, while a running task keeps its configured group
until its next deploy. The first ``AccessDenied`` therefore stops the writer for the rest of the
process: one warning (a count, never text), nothing more sent, everything after it dropped, and
:attr:`CloudWatchConversationLog.enabled` false so recorders stop building records at all. A missing
group (``ResourceNotFoundException``) is not that: its records are dropped and the next batch tries
again, so a task that started before the group existed starts writing once it does.

Off when no group is configured (FR-016): :func:`conversation_log` then returns a
:class:`NullConversationLog`, every recorder built on it does nothing, and no client is created.
"""

from __future__ import annotations

import itertools
import json
import logging
import math
import queue
import re
import threading
import time
from collections import OrderedDict
from collections.abc import Callable, Iterator, Mapping
from dataclasses import dataclass
from datetime import UTC, date, datetime
from typing import Any, Literal, Protocol

from concierge.config import get_settings

__all__ = [
    "CONVERSATION_EVENTS",
    "FLOW_VALUE",
    "MAX_EVENT_BYTES",
    "SCHEMA_VERSION",
    "TRUNCATION_MARKER",
    "CloudWatchConversationLog",
    "ConversationLog",
    "ConversationRecorder",
    "NullConversationLog",
    "cloudwatch_logs_client",
    "configure_conversation_log",
    "conversation_log",
    "encode_event",
    "shutdown_conversation_log",
    "stream_name",
]

logger = logging.getLogger(__name__)

flow_logger = logging.getLogger("concierge.call_flow")
"""Where :meth:`ConversationRecorder.flow` writes its application log line — one logger, so a
Logs Insights query over the services' own groups finds every step by one prefix."""

SCHEMA_VERSION = 1

CONVERSATION_EVENTS = frozenset(
    {"session_start", "user_turn", "assistant_turn", "tool_call", "tool_result", "session_end"}
)
"""The events schema v1 began with: the conversation itself, opened and closed. Every other event
is a call-flow event (``observability/call_flow.py``)."""

FLOW_VALUE = re.compile(r"[A-Za-z0-9_.:#\-]{1,128}")
"""What a string must look like to go on an application log line: an id or an enum. Anything else —
a sentence, a name — stays in the conversation log, the one place words may go (FR-018). ``#`` is
in it for the call's own id, Pipecat's ``SmallWebRTCConnection#<n>-<hex>``: without it every line
said ``call_id=-`` and the services' logs could not be joined (2026-10-12). It is also the shape
:func:`~concierge.observability.call_flow.flow_id` holds a client-sent id to, so the brain logs the
id it is sent under the same rule."""

_EVENT_OVERHEAD_BYTES = 26
"""What CloudWatch adds to each event's UTF-8 message size when counting it against its limits."""

MAX_EVENT_BYTES = 256 * 1024 - _EVENT_OVERHEAD_BYTES
"""The largest message one log event may carry. A larger record is cut to fit, never dropped."""

TRUNCATION_MARKER = " ...[truncated]"
"""Ends a field that was cut to fit :data:`MAX_EVENT_BYTES`, so a cut is visible to a reader and
findable in Logs Insights (``filter text like /\\[truncated\\]/``)."""

MAX_BATCH_EVENTS = 10_000
MAX_BATCH_BYTES = 1_048_576
"""``PutLogEvents``' own per-call limits (events; message bytes plus the per-event overhead)."""

DEFAULT_QUEUE_SIZE = 10_000
"""Records waiting to be sent before new ones are dropped. A voice turn is a handful of records, so
this is minutes of every session on a task even with AWS unreachable."""

DEFAULT_FLUSH_INTERVAL_SECONDS = 2.0
"""How long a record may wait for its batch to fill before it is sent anyway."""

DEFAULT_SHUTDOWN_TIMEOUT_SECONDS = 5.0
"""How long shutdown waits for queued records to be sent. ECS allows 30s between SIGTERM and
SIGKILL, most of which the voice drain already uses."""

_DROP_WARNING_INTERVAL_SECONDS = 60.0

_ACCESS_DENIED_CODES = frozenset({"AccessDeniedException", "AccessDenied"})
"""AWS error codes meaning the task role may not write to the group — what the infrastructure's
kill switch looks like from a running task. They stop the writer for the process."""
_CREATED_STREAMS_REMEMBERED = 4096
"""Streams known to exist. Forgetting one only costs a repeat ``CreateLogStream``, which answers
"already exists"."""

_PAYLOAD_FIELDS = ("text", "result", "args", "generated", "unheard")
"""The fields that carry conversation content, and so the only ones cut to fit. ``generated`` and
``unheard`` are a reply's words the caller never heard (``reply_spoken``, ``reply_heard``)."""

_MAX_CUT_PASSES = 16
"""Passes at cutting one field to fit; each lands near the limit, so two or three is typical."""

_STREAM_UNSAFE = re.compile(r"[:*]")
"""Characters a log stream name may not contain. A brain thread id is ``<user>:<session>``."""

Service = Literal["voice", "agents"]


class ConversationLog(Protocol):
    """Where conversation records go. :func:`conversation_log` returns the process's one."""

    @property
    def enabled(self) -> bool: ...

    @property
    def dropped(self) -> int: ...

    def write(self, stream: str, record: Mapping[str, Any], *, timestamp_ms: int) -> None:
        """Queue one record for ``stream``. Never blocks and never raises."""
        ...

    def flush(self, stream: str | None = None, *, timeout_seconds: float | None = None) -> None:
        """Send what is queued for ``stream`` (every stream when ``None``) now rather than when
        its batch fills. Waits up to ``timeout_seconds`` for that, and not at all without one."""
        ...

    def close(self, timeout_seconds: float = DEFAULT_SHUTDOWN_TIMEOUT_SECONDS) -> None:
        """Send everything queued, then stop. Blocks up to ``timeout_seconds``."""
        ...


class NullConversationLog:
    """The conversation log when none is configured (FR-016): records nothing, sends nothing."""

    @property
    def enabled(self) -> bool:
        return False

    @property
    def dropped(self) -> int:
        return 0

    def write(self, stream: str, record: Mapping[str, Any], *, timestamp_ms: int) -> None:
        return None

    def flush(self, stream: str | None = None, *, timeout_seconds: float | None = None) -> None:
        return None

    def close(self, timeout_seconds: float = DEFAULT_SHUTDOWN_TIMEOUT_SECONDS) -> None:
        return None


@dataclass(frozen=True, slots=True)
class _Record:
    stream: str
    timestamp_ms: int
    message: str
    size: int


@dataclass(frozen=True, slots=True)
class _Flush:
    stream: str | None
    done: threading.Event | None = None


_STOP = object()


class CloudWatchConversationLog:
    """Sends conversation records to one CloudWatch Logs group, batched on a background thread.

    ``client_factory`` builds the ``logs`` client on that thread, at the first send — so a missing
    credential or an unreachable endpoint costs dropped records, never a failed startup — and is
    retried at the next batch if it raised.
    """

    def __init__(
        self,
        log_group: str,
        *,
        client_factory: Callable[[], Any],
        queue_size: int = DEFAULT_QUEUE_SIZE,
        flush_interval_seconds: float = DEFAULT_FLUSH_INTERVAL_SECONDS,
        max_batch_events: int = MAX_BATCH_EVENTS,
        max_batch_bytes: int = MAX_BATCH_BYTES,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        self._log_group = log_group
        self._client_factory = client_factory
        self._client: Any = None
        self._queue: queue.Queue[object] = queue.Queue(maxsize=queue_size)
        self._flush_interval = flush_interval_seconds
        self._max_batch_events = max_batch_events
        self._max_batch_bytes = max_batch_bytes
        self._clock = clock
        self._created_streams: OrderedDict[str, None] = OrderedDict()
        self._lock = threading.Lock()
        self._thread: threading.Thread | None = None
        self._closed = False
        self._stopped = False
        self._dropped = 0
        self._last_drop_warning_at: float | None = None

    @property
    def enabled(self) -> bool:
        """False once write access was refused: recorders then stop building records at all."""
        return not self._stopped

    @property
    def dropped(self) -> int:
        with self._lock:
            return self._dropped

    # --- caller side: any thread, never blocks, never raises ------------------------------------

    def write(self, stream: str, record: Mapping[str, Any], *, timestamp_ms: int) -> None:
        try:
            if self._closed or self._stopped:
                self._count_drop(1, "log closed" if self._closed else "writes stopped", stream)
                return
            message = encode_event(record)
            size = len(message.encode("utf-8")) + _EVENT_OVERHEAD_BYTES
            self._start()
            self._queue.put_nowait(_Record(stream, timestamp_ms, message, size))
        except queue.Full:
            self._count_drop(1, "queue full", stream)
        except Exception as exc:
            self._count_drop(1, type(exc).__name__, stream)

    def flush(self, stream: str | None = None, *, timeout_seconds: float | None = None) -> None:
        if self._thread is None or self._closed or self._stopped:
            return
        done = threading.Event() if timeout_seconds is not None else None
        try:
            self._queue.put_nowait(_Flush(stream, done))
        except queue.Full:
            # The batch goes out on its own timer anyway; a flush is only ever an early send.
            return
        if done is not None:
            done.wait(timeout_seconds)

    def close(self, timeout_seconds: float = DEFAULT_SHUTDOWN_TIMEOUT_SECONDS) -> None:
        with self._lock:
            if self._closed:
                return
            self._closed = True
            thread = self._thread
        if thread is None:
            return
        try:
            self._queue.put(_STOP, timeout=timeout_seconds)
        except queue.Full:
            logger.warning("conversation log: queue still full at shutdown; unsent records lost")
            return
        thread.join(timeout_seconds)
        if thread.is_alive():
            logger.warning("conversation log: shutdown timed out with records still unsent")

    def _start(self) -> None:
        if self._thread is not None:
            return
        with self._lock:
            if self._thread is None:
                thread = threading.Thread(target=self._run, name="conversation-log", daemon=True)
                thread.start()
                self._thread = thread

    def _count_drop(self, count: int, reason: str, stream: str | None) -> None:
        """Count dropped records and say so — how many, why, which stream — never what they said."""
        with self._lock:
            self._dropped += count
            total = self._dropped
            now = self._clock()
            # Once writes have stopped, their one warning has been logged: count, say nothing.
            due = not self._stopped and (
                self._last_drop_warning_at is None
                or now - self._last_drop_warning_at >= _DROP_WARNING_INTERVAL_SECONDS
            )
            if due:
                self._last_drop_warning_at = now
        if due:
            logger.warning(
                "conversation log dropped %d record(s) (%s, stream=%s); %d dropped since start",
                count,
                reason,
                stream or "-",
                total,
            )

    # --- the sending thread ---------------------------------------------------------------------

    def _run(self) -> None:
        pending: dict[str, list[_Record]] = {}
        sizes: dict[str, int] = {}
        deadline: float | None = None
        while True:
            if deadline is not None and self._clock() >= deadline:
                self._send_pending(pending, sizes, None)
            if not pending:
                deadline = None
            timeout = None if deadline is None else max(0.0, deadline - self._clock())
            try:
                item = self._queue.get(timeout=timeout)
            except queue.Empty:
                continue
            if item is _STOP:
                self._send_pending(pending, sizes, None)
                return
            if isinstance(item, _Flush):
                self._send_pending(pending, sizes, item.stream)
                if item.done is not None:
                    item.done.set()
                continue
            if not isinstance(item, _Record):  # pragma: no cover - nothing else is ever queued
                continue
            batch = pending.get(item.stream)
            if batch and (
                len(batch) >= self._max_batch_events
                or sizes[item.stream] + item.size > self._max_batch_bytes
            ):
                self._send_pending(pending, sizes, item.stream)
            pending.setdefault(item.stream, []).append(item)
            sizes[item.stream] = sizes.get(item.stream, 0) + item.size
            if deadline is None:
                deadline = self._clock() + self._flush_interval

    def _send_pending(
        self, pending: dict[str, list[_Record]], sizes: dict[str, int], stream: str | None
    ) -> None:
        streams = list(pending) if stream is None else [stream] if stream in pending else []
        for name in streams:
            sizes.pop(name, None)
            self._put(name, pending.pop(name))

    def _put(self, stream: str, batch: list[_Record]) -> None:
        # Sorted: PutLogEvents wants a batch in timestamp order, and records from concurrent hooks
        # on one session can be queued a moment out of it.
        if self._stopped:
            self._count_drop(len(batch), "writes stopped", stream)
            return
        events = [
            {"timestamp": record.timestamp_ms, "message": record.message}
            for record in sorted(batch, key=lambda record: record.timestamp_ms)
        ]
        try:
            if self._client is None:
                self._client = self._client_factory()
            client = self._client
            self._ensure_stream(client, stream)
            try:
                response = client.put_log_events(
                    logGroupName=self._log_group, logStreamName=stream, logEvents=events
                )
            except Exception as exc:
                if _error_code(exc) != "ResourceNotFoundException":
                    raise
                # The stream is gone (or was never made): make it once more, then retry once.
                self._created_streams.pop(stream, None)
                self._ensure_stream(client, stream)
                response = client.put_log_events(
                    logGroupName=self._log_group, logStreamName=stream, logEvents=events
                )
        except Exception as exc:
            code = _error_code(exc)
            if code in _ACCESS_DENIED_CODES:
                self._stop(len(events), code, stream)
                return
            self._count_drop(
                len(events), f"{type(exc).__name__} {code}" if code else type(exc).__name__, stream
            )
            return
        rejected = _rejected_count(response, len(events))
        if rejected:
            self._count_drop(rejected, "rejected by CloudWatch", stream)

    def _stop(self, count: int, code: str, stream: str) -> None:
        """Write access was refused: stop writing for the rest of the process, and say so once."""
        with self._lock:
            self._stopped = True
            self._dropped += count
            total = self._dropped
        logger.warning(
            "conversation log stopped for this process: %s (stream=%s) — the task role may no "
            "longer write to the group; %d record(s) dropped, nothing more is sent until the task "
            "restarts",
            code,
            stream,
            total,
        )

    def _ensure_stream(self, client: Any, stream: str) -> None:
        if stream in self._created_streams:
            return
        try:
            client.create_log_stream(logGroupName=self._log_group, logStreamName=stream)
        except Exception as exc:
            if _error_code(exc) != "ResourceAlreadyExistsException":
                raise
        self._created_streams[stream] = None
        if len(self._created_streams) > _CREATED_STREAMS_REMEMBERED:
            self._created_streams.popitem(last=False)


def _error_code(exc: BaseException) -> str | None:
    """The AWS error code of a botocore ``ClientError``, without importing botocore here."""
    response = getattr(exc, "response", None)
    if not isinstance(response, dict):
        return None
    code = (response.get("Error") or {}).get("Code")
    return str(code) if code else None


def _rejected_count(response: Any, sent: int) -> int:
    """How many of ``sent`` events CloudWatch refused (too old, too new, or past retention)."""
    if not isinstance(response, dict):
        return 0
    info = response.get("rejectedLogEventsInfo")
    if not isinstance(info, dict):
        return 0
    rejected: set[int] = set()
    too_new = info.get("tooNewLogEventStartIndex")
    if isinstance(too_new, int):
        rejected.update(range(too_new, sent))
    for key in ("tooOldLogEventEndIndex", "expiredLogEventEndIndex"):
        end = info.get(key)
        if isinstance(end, int):
            rejected.update(range(0, min(end, sent)))
    return len(rejected)


# --- records -------------------------------------------------------------------------------------


def _json_default(value: Any) -> Any:
    dump = getattr(value, "model_dump", None)
    if callable(dump):
        return dump(mode="json")
    if isinstance(value, set | frozenset):
        return sorted(value, key=str)
    return str(value)


def _dumps(value: Any) -> str:
    return json.dumps(value, ensure_ascii=False, separators=(",", ":"), default=_json_default)


def _size(message: str) -> int:
    return len(message.encode("utf-8"))


def encode_event(record: Mapping[str, Any]) -> str:
    """One record as the JSON message of one log event, cut to fit :data:`MAX_EVENT_BYTES`.

    An oversized record keeps its shape: its content fields (``text``, ``result``, ``args``,
    largest first) are cut and end in :data:`TRUNCATION_MARKER`, and a structured ``args`` or
    ``result`` becomes the cut JSON text of itself. Identifiers are never cut. A record is never
    dropped for its size.
    """
    message = _dumps(record)
    if _size(message) <= MAX_EVENT_BYTES:
        return message
    trimmed = dict(record)
    present = [key for key in _PAYLOAD_FIELDS if trimmed.get(key) is not None]
    for key in sorted(present, key=lambda key: -_size(_dumps(trimmed[key]))):
        value = trimmed[key]
        raw = value if isinstance(value, str) else _dumps(value)
        keep = len(raw)
        for _ in range(_MAX_CUT_PASSES):
            trimmed[key] = raw[:keep] + TRUNCATION_MARKER
            message = _dumps(trimmed)
            overflow = _size(message) - MAX_EVENT_BYTES
            if overflow <= 0 or keep == 0:
                break
            # Cut by what the kept text costs per character once encoded — an escaped quote is two
            # bytes, an accented letter two, an emoji four — so a cut lands near the limit rather
            # than taking the whole field. A miss is corrected by the next pass.
            per_char = max(1.0, (_size(_dumps(raw[:keep])) - 2) / keep)
            keep = max(0, keep - max(1, math.ceil(overflow / per_char)))
        if _size(message) <= MAX_EVENT_BYTES:
            return message
    # Only identifiers left and still too large: nothing a hook produces, but never raise for it.
    return _dumps({key: record.get(key) for key in ("v", "ts", "service", "event")})


def stream_name(service: Service, day: date, conversation_id: str) -> str:
    """``<service>/<YYYY-MM-DD>/<conversation id>`` — one stream per conversation (FR-020).

    ``:`` and ``*`` are not allowed in a stream name, so they become ``_``; the name is capped at
    CloudWatch's 512 characters.
    """
    safe_id = _STREAM_UNSAFE.sub("_", conversation_id.strip()) or "unknown"
    return f"{service}/{day.isoformat()}/{safe_id}"[:512]


def _utcnow() -> datetime:
    return datetime.now(UTC)


def _flow_value(value: Any) -> str | None:
    """``value`` as it may appear on an application log line, or ``None`` when it may not."""
    if isinstance(value, bool):
        return "true" if value else "false"
    if isinstance(value, int | float):
        return str(value)
    if isinstance(value, str) and FLOW_VALUE.fullmatch(value):
        return value
    return None


class ConversationRecorder:
    """One conversation's view of the conversation log: who and where are fixed once, so each hook
    names only what happened.

    Every method is safe to call from a hot path: with the log off it returns at once, and with it
    on it queues one record and returns. None of them raises.

    ``call_id`` names the call both services are part of (the voice stage's connection id, sent to
    the brain as ``X-Call-Id``) and defaults to the session id; ``turn_id`` the brain turn the
    voice stage asked for. ``sequence`` numbers the records: one per recorder by default, shared
    when several recorders write one call (the brain builds one per turn).
    """

    def __init__(
        self,
        log: ConversationLog,
        *,
        service: Service,
        channel: str,
        session_id: str,
        thread_id: str | None = None,
        user_id: str | None = None,
        call_id: str | None = None,
        turn_id: str | None = None,
        sequence: Iterator[int] | None = None,
        now: Callable[[], datetime] = _utcnow,
    ) -> None:
        self._log = log
        self._now = now
        self._sequence = sequence if sequence is not None else itertools.count(1)
        self._identity: dict[str, str] = {
            "service": service,
            "channel": channel,
            "session_id": session_id,
            "call_id": call_id or session_id,
        }
        if thread_id:
            self._identity["thread_id"] = thread_id
        if user_id:
            self._identity["user_id"] = user_id
        if turn_id:
            self._identity["turn_id"] = turn_id
        self._stream = stream_name(service, now().date(), session_id or thread_id or "")

    @property
    def enabled(self) -> bool:
        return self._log.enabled

    def attribute(self, *, suggestion_id: str) -> None:
        """Stamp every later record, and the application log line of every later step, with the
        concierge suggestion this conversation came from (concierge-agent-parity FR-034), so a
        tap, a hold and a booking can be counted against it. An id that is not shaped like one
        is ignored. Never raises."""
        if isinstance(suggestion_id, str) and FLOW_VALUE.fullmatch(suggestion_id):
            self._identity["suggestion_id"] = suggestion_id

    @property
    def stream(self) -> str:
        return self._stream

    @property
    def call_id(self) -> str:
        return self._identity["call_id"]

    def session_start(self, **fields: Any) -> None:
        self.flow("session_start", **fields)

    def session_end(self, **fields: Any) -> None:
        self.flow("session_end", **fields)
        self.flush()

    def user_turn(self, text: str | None, *, at: datetime | None = None) -> None:
        if text and text.strip():
            self._emit("user_turn", at=at, text=text)

    def assistant_turn(self, text: str | None, *, at: datetime | None = None) -> None:
        if text and text.strip():
            self._emit("assistant_turn", at=at, text=text)

    def tool_call(
        self, tool: str | None, tool_call_id: str | None, args: Any, *, at: datetime | None = None
    ) -> None:
        self._emit("tool_call", at=at, tool=tool, tool_call_id=tool_call_id, args=args)

    def tool_result(
        self, tool: str | None, tool_call_id: str | None, result: Any, *, at: datetime | None = None
    ) -> None:
        self._emit("tool_result", at=at, tool=tool, tool_call_id=tool_call_id, result=result)

    def flow(
        self,
        event: str,
        *,
        at: datetime | None = None,
        words: Mapping[str, str] | None = None,
        **fields: Any,
    ) -> None:
        """One step of the call. Always an application log line — ids, counts and enums only, a
        field that is anything else is left off it — and, with the log on, the full record.
        ``words`` are fields that carry conversation content: the full record only, never the line,
        even a one-word reply that would pass for an enum there."""
        try:
            seq = next(self._sequence)
        except Exception:
            seq = 0
        try:
            flow_logger.info("call_flow %s", self._flow_line(event, seq, fields))
        except Exception:
            logger.warning("call flow: could not log a %s event", event)
        self._emit(event, at=at, seq=seq, **fields, **(words or {}))

    def _flow_line(self, event: str, seq: int, fields: Mapping[str, Any]) -> str:
        identity = self._identity
        parts = [
            f"event={event}",
            f"service={identity['service']}",
            f"call_id={_flow_value(identity['call_id']) or '-'}",
            f"seq={seq}",
        ]
        turn = _flow_value(identity.get("turn_id"))
        if turn is not None:
            parts.append(f"turn_id={turn}")
        suggestion = identity.get("suggestion_id")
        if suggestion is not None and "suggestion_id" not in fields:
            parts.append(f"suggestion_id={suggestion}")
        for key, value in fields.items():
            shown = _flow_value(value)
            if shown is not None:
                parts.append(f"{key}={shown}")
        return " ".join(parts)

    def flush(self) -> None:
        """Ask for this conversation's records to be sent now — never waits for it."""
        if not self._log.enabled:
            return
        try:
            self._log.flush(self._stream)
        except Exception:
            logger.warning("conversation log: flush request failed (stream=%s)", self._stream)

    def _emit(
        self, event: str, *, at: datetime | None = None, seq: int | None = None, **fields: Any
    ) -> None:
        if not self._log.enabled:
            return
        try:
            moment = at if at is not None else self._now()
            record: dict[str, Any] = {
                "v": SCHEMA_VERSION,
                "ts": moment.astimezone(UTC)
                .isoformat(timespec="milliseconds")
                .replace("+00:00", "Z"),
                **self._identity,
                "seq": seq if seq is not None else next(self._sequence),
                "event": event,
            }
            record.update((key, value) for key, value in fields.items() if value is not None)
            self._log.write(self._stream, record, timestamp_ms=int(moment.timestamp() * 1000))
        except Exception:
            logger.warning(
                "conversation log: could not record a %s event (stream=%s)", event, self._stream
            )


# --- the process's one log -----------------------------------------------------------------------

_log: ConversationLog = NullConversationLog()


def cloudwatch_logs_client(region: str) -> Any:
    """A ``logs`` client on the default credential chain (the ECS task role when deployed), with
    short timeouts: a stalled endpoint holds up only the sending thread, never a call."""
    import boto3  # type: ignore[import-untyped]
    from botocore.config import Config  # type: ignore[import-untyped]

    return boto3.client(
        "logs",
        region_name=region,
        config=Config(
            connect_timeout=3,
            read_timeout=10,
            retries={"max_attempts": 3, "mode": "standard"},
        ),
    )


def configure_conversation_log() -> ConversationLog:
    """Build the process's conversation log from settings, once. Off unless a group is named.

    Called from both services' lifespans, beside ``configure_tracing``. Builds nothing that talks
    to AWS: the client is made on the sending thread at the first send.
    """
    global _log
    if _log.enabled:
        return _log
    settings = get_settings()
    group = settings.conversation_log_group
    if not group:
        logger.info("conversation log off (CONCIERGE_CONVERSATION_LOG_GROUP unset or invalid)")
        return _log
    region = settings.aws_region
    _log = CloudWatchConversationLog(group, client_factory=lambda: cloudwatch_logs_client(region))
    logger.info("conversation log on (group=%s, region=%s)", group, region)
    return _log


def conversation_log() -> ConversationLog:
    """The process's conversation log — a :class:`NullConversationLog` until configured."""
    return _log


def shutdown_conversation_log(timeout_seconds: float = DEFAULT_SHUTDOWN_TIMEOUT_SECONDS) -> None:
    """Send what is queued and stop. Blocking: an async caller runs it in a thread."""
    global _log
    closing, _log = _log, NullConversationLog()
    closing.close(timeout_seconds)
