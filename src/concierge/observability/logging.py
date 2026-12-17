"""Application log hygiene — keep conversational free text out of stdout/stderr (FR-012, SC-006).

The voice stage's pipeline runs on `pipecat`, which logs through **loguru**, not the standard
library. Two consequences make this its own module rather than a line in ``basicConfig``:

* loguru installs a default stderr sink at level ``DEBUG`` the moment it is imported, and that sink
  is **not** configured by ``logging.basicConfig`` — verified: ``basicConfig(level=INFO)`` leaves
  loguru's handler at level 10. So ``CONCIERGE_LOG_LEVEL`` never gated it, and the default sink was
  live in every environment including production.
* at ``DEBUG``, pipecat prints **both directions of the conversation** verbatim:

      Committed transcript: [Um, is the haircut available there at that time?]
      Generating TTS [Your yes did register — the booking is done and confirmed.]

  (pipecat's STT service ×3 and ``services/tts_service.py`` ×2 — measured on a live call,
  2026-08-26, on the cascade pipeline since removed. The floor stays: any pipecat service may log
  conversation text at ``DEBUG``.)

That defeats the whole point of masking trace exports: everything
``observability.masking`` keeps out of Langfuse was simultaneously written to the container's
stderr and retained by the log driver.

Every conversational log site in pipecat is at ``DEBUG``; nothing at ``INFO`` or above carries
transcript text. So flooring loguru at ``INFO`` removes the free text while keeping every
operational line (pipeline start/stop, vendor connection state, failover). The floor is a floor,
not an override: a deployment that raises ``CONCIERGE_LOG_LEVEL`` to ``WARNING`` still gets
``WARNING``.
"""

from __future__ import annotations

import logging
import sys
from typing import Any

__all__ = [
    "MINIMUM_URL_LOG_LEVEL",
    "MINIMUM_VENDOR_LOG_LEVEL",
    "ADDRESS_BEARING_LOGGERS",
    "URL_BEARING_LOGGERS",
    "configure_log_hygiene",
]

MINIMUM_VENDOR_LOG_LEVEL = "INFO"
"""The most verbose level a third-party vendor sink may use.

``DEBUG`` is the only level at which pipecat prints transcripts and synthesised speech, so this is
exactly the boundary between "operationally useful" and "the conversation itself".
"""

CONVERSATION_BEARING_LOGGERS = (
    # Vendor websockets — the OpenAI Realtime socket today. At DEBUG this dumps every frame it
    # receives, and a speech vendor's frames ARE the conversation: transcription events and the
    # reply's transcript. Measured on a real call over the old STT socket — 46 transcript-bearing
    # frames in one conversation.
    "websockets.client",
    "websockets.server",
    # The media transport. No transcript text, but ~18k lines of per-packet RTP noise in one call,
    # which buries anything worth reading and is why the leak above went unnoticed.
    "aiortc",
    "aioice",
    # The model client. At DEBUG it logs each request's full `json_data`, which is the ENTIRE
    # prompt — system prompt plus the whole conversation history, so every utterance the caller
    # has made this session, re-logged on every turn. Measured on the brain container: one
    # utterance present 20 times after a 20-turn session.
    "openai._base_client",
    "openai",
    # The SSE layer. Logs each streamed chunk, which is the model's generated reply text —
    # the same output FR-012 exists to keep out of application logs.
    "sse_starlette",
    "sse_starlette.sse",
    # The AWS SDK. At DEBUG `botocore.endpoint` logs each request's full body and
    # `botocore.parsers` each response's: a bedrock-runtime Converse call's body is the whole
    # conversation, and a conversation-log `PutLogEvents` body is the conversation log itself
    # (FR-018 — that text belongs in its own log group, never in this one). The parent logger
    # covers every `botocore.*` child.
    "botocore",
)
"""Third-party **stdlib** loggers pinned to :data:`MINIMUM_VENDOR_LOG_LEVEL`.

Separate from the loguru sink and needed for a different reason. ``logging.basicConfig`` DOES gate
these, so they are quiet at the default ``INFO`` — but BOTH services deliberately run at
``CONCIERGE_LOG_LEVEL=DEBUG`` in local dev (``scripts/run-voice-host.sh`` and
``docker-compose.local.yml``) to debug our own code, and that turns the vendor dumps on with it.
Raising the app's own verbosity should not be the same act as printing what the caller said.

The list covers both services because both leak, by different routes: the voice stage through the
vendor socket's frames, the brain through the model client's request bodies (the entire conversation
history, re-logged every turn) and the SSE layer's streamed reply chunks.
"""

MINIMUM_URL_LOG_LEVEL = "WARNING"
"""The most verbose level an HTTP client library may log at.

One floor above :data:`MINIMUM_VENDOR_LOG_LEVEL` because the leak sits one level higher: httpx
logs every request line at ``INFO`` (``HTTP Request: GET <full url> "HTTP/1.1 200 OK"``), and a
provider search's URL carries the caller's position as ``lat``/``lng`` query parameters. At the
default ``INFO`` that is a location trail for every caller, written to stdout and kept by the log
driver.
"""

URL_BEARING_LOGGERS = (
    # The backend client (``tools/backend_http.py``'s ``HttpxTransport``) and the model client
    # both sit on httpx. Its INFO request line prints the full URL — a search's ``lat``/``lng``
    # included — and its DEBUG lines add headers, which carry the bearer token.
    "httpx",
    # httpx's transport layer: request/response bodies and headers at DEBUG.
    "httpcore",
)
"""Stdlib loggers pinned to :data:`MINIMUM_URL_LOG_LEVEL` — HTTP plumbing whose ordinary ``INFO``
output is a URL, and whose URLs carry caller data. Pinned the same way as
:data:`CONVERSATION_BEARING_LOGGERS`, one floor higher. A failed backend request still surfaces:
the client records every outcome itself (``BackendCallRecord``), without the URL."""


ADDRESS_BEARING_LOGGERS = (
    # aioice logs every ICE connectivity check at INFO with both peers' (ip, port) pairs
    # (`CandidatePair((ip, port) -> (ip, port))`, ice.py's `log_info`), and the gathered and
    # remote candidates with them. At the service's INFO level that writes the caller's network
    # address to stderr on every call (FR-080). WARNING keeps real failures, drops the trail.
    "aioice",
)
"""Stdlib loggers pinned to :data:`MINIMUM_URL_LOG_LEVEL` because their ordinary ``INFO`` output is
a caller's network address. Floored regardless of the app's level: lowering ``CONCIERGE_LOG_LEVEL``
to ``DEBUG`` must not bring the addresses back."""


class _RedactAccessClient(logging.Filter):
    """Replace the client address in uvicorn's access line with ``-``.

    uvicorn's access record is ``(client_addr, method, path, http_version, status)``; with proxy
    headers trusted, ``client_addr`` is the caller's address taken from ``X-Forwarded-For``. The
    request line stays useful (method, path, status) without naming the caller (FR-080).
    """

    def filter(self, record: logging.LogRecord) -> bool:
        args = record.args
        if isinstance(args, tuple) and args:
            record.args = ("-", *args[1:])
        return True


def _effective_vendor_level(log_level: str) -> int:
    """The least verbose of the app's level and :data:`MINIMUM_VENDOR_LOG_LEVEL`.

    Raising the app to ``WARNING`` is honoured; lowering it to ``DEBUG`` — which local dev does
    deliberately, to debug our own code — cannot re-enable vendor transcript logging. An
    unparsable level name falls back to the floor rather than being trusted (fail closed).
    """
    # getLevelName returns the numeric level for a known name and a plain string for an unknown
    # one, so the isinstance check is the parse — not defensive noise.
    requested: object = logging.getLevelName(log_level.upper())
    floor: object = logging.getLevelName(MINIMUM_VENDOR_LOG_LEVEL)
    floor_level = floor if isinstance(floor, int) else logging.INFO
    requested_level = requested if isinstance(requested, int) else floor_level
    return max(requested_level, floor_level)


def configure_log_hygiene(log_level: str) -> None:
    """Keep vendor libraries from printing the conversation, on BOTH logging systems.

    Called from both FastAPI lifespans, next to ``logging.basicConfig`` — the voice stage is where
    pipecat runs, but the brain imports it transitively, so both processes are pinned rather than
    relying on which one happens to import what.

    Two independent leaks, two mechanisms, because the vendors do not share a logging framework:

    * **loguru** (pipecat) — installs its own DEBUG stderr sink that ``basicConfig`` never
      configures, so this was live in every environment including production.
    * **stdlib** (``websockets`` in the voice stage, ``openai``/``sse_starlette`` in the brain) —
      ``basicConfig`` *does* gate these, so they are quiet at the default ``INFO``; but both
      services run at ``CONCIERGE_LOG_LEVEL=DEBUG`` in local dev on purpose, and that dumps the
      vendor socket's frames, the model client's full request body (the whole conversation history,
      re-logged every turn) and the SSE layer's reply chunks. Pinned explicitly so the app's own
      verbosity and the caller's privacy stop being the same switch.
    * **httpx/httpcore** — pinned one floor higher (``WARNING``), because httpx's request line,
      the full URL with a search's caller coordinates in it, is logged at ``INFO``: the level
      every environment runs at by default.

    The loguru half is a no-op when loguru is not installed: the brain runs without the ``voice``
    extra, and a missing optional dependency must not stop the service from starting.
    """
    effective = _effective_vendor_level(log_level)

    # stdlib vendors first — this half has no optional dependency and must not be skipped if the
    # loguru import below fails.
    for name in CONVERSATION_BEARING_LOGGERS:
        logging.getLogger(name).setLevel(effective)
    url_floor: object = logging.getLevelName(MINIMUM_URL_LOG_LEVEL)
    url_level = max(effective, url_floor if isinstance(url_floor, int) else logging.WARNING)
    for name in URL_BEARING_LOGGERS:
        logging.getLogger(name).setLevel(url_level)

    address_level = max(effective, url_level)
    for name in ADDRESS_BEARING_LOGGERS:
        logging.getLogger(name).setLevel(address_level)

    # uvicorn installs its access handler before the lifespan runs, so the filter goes on the
    # logger (not a handler); idempotent because both lifespans, and tests, call this repeatedly.
    # Filtered rather than silenced: the request line (method, path, status) is operational.
    access_logger = logging.getLogger("uvicorn.access")
    if not any(isinstance(f, _RedactAccessClient) for f in access_logger.filters):
        access_logger.addFilter(_RedactAccessClient())

    try:
        from loguru import logger as loguru_logger
    except ImportError:  # pragma: no cover - only when the voice extra is absent
        return

    # Replace the default DEBUG stderr sink rather than adding a second one — adding would leave
    # the original in place and every transcript would still be printed by it.
    loguru_logger.remove()
    loguru_logger.add(_stderr(), level=effective)


def _stderr() -> Any:
    """The stream loguru's own default sink writes to, resolved at call time.

    Indirected so a process that has reassigned ``sys.stderr`` (uvicorn's reloader does) gets the
    current one rather than a stale reference captured at import.
    """
    return sys.stderr
