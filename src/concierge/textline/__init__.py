"""The concierge text channel (2026-10-29): typing, independent of the voice line.

The user rule: typing and voice are fully independent, "one should not affect the other". A typed
message is its own HTTPS request, ``POST /v1/concierge/messages``, answered with a streamed reply
(``text/event-stream``). It never opens, waits for or touches the WebRTC voice line or the OpenAI
realtime session, and takes no voice lease. Voice stays as it is. Both write to the same chat
history conversation, and both reach the same brain thread, keyed by the conversation id (D2).

It is served by the voice service (svc_voice, the same 8443 host as ``/webrtc/offer``, D1) and
mounted by ``transport.runner.create_app``, but lives outside ``transport/``: it authenticates the
caller's bearer, which is identity logic ``transport/`` is guarded against. The full contract
(request, errors, events, timeouts) is ``docs/SPECIFICATION.md`` §4.10 and ``docs/VOICE.md`` §4.5.

- **Auth.** ``Authorization: Bearer <client access token>``, checked with squoot_be
  (``GET /v1/auth/me``, cached; :mod:`concierge.textline.auth`). No voice permission is asked for.
- **Turn.** :mod:`concierge.textline.channel`: one brain turn with ``X-Modality: text``.
- **Kill switches.** ``CONCIERGE_TEXT_CHANNEL_ENABLED`` turns this route off (503
  ``text_disabled``). The voice kill switch does not (D4).
"""

from __future__ import annotations

import logging
from collections.abc import Callable
from typing import Any

from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse, Response
from sse_starlette.event import ServerSentEvent
from sse_starlette.sse import EventSourceResponse

from concierge.config import get_settings
from concierge.textline.auth import AuthUnavailable, BearerValidator, TextUnauthorized
from concierge.textline.channel import (
    TextChannel,
    TextChannelError,
    TurnHints,
    canonical_uuid,
    parse_request,
)

__all__ = [
    "TEXT_MESSAGES_PATH",
    "BearerValidator",
    "TextChannel",
    "TurnHints",
    "mount_text_channel",
]

logger = logging.getLogger(__name__)

TEXT_MESSAGES_PATH = "/v1/concierge/messages"
_PING_SECONDS = 15


def _refused(error: TextChannelError) -> JSONResponse:
    return JSONResponse(
        status_code=error.status, content={"code": error.code, "detail": error.detail}
    )


def _bearer(request: Request) -> str | None:
    header = request.headers.get("authorization") or ""
    scheme, _, token = header.partition(" ")
    if scheme.lower() != "bearer" or not token.strip():
        return None
    return token.strip()


def _ping() -> ServerSentEvent:
    return ServerSentEvent(comment="ping")


def mount_text_channel(
    app: FastAPI,
    *,
    hints: Callable[[Request], TurnHints],
    ping_seconds: int = _PING_SECONDS,
) -> None:
    """Add the text channel's routes to the voice app. Its collaborators are read from
    ``app.state`` per request: ``brain_bridge`` and ``history_client`` (the voice service's own,
    built once in its lifespan), ``text_bearer_validator`` and ``text_channel``."""
    if getattr(app.state, "text_channel", None) is None:
        app.state.text_channel = TextChannel(
            timeout_seconds=get_settings().text_turn_timeout_seconds
        )
    if not hasattr(app.state, "text_bearer_validator"):
        app.state.text_bearer_validator = None

    async def _caller(request: Request) -> tuple[str, str]:
        token = _bearer(request)
        if token is None:
            raise TextChannelError(401, "unauthorized")
        validator: BearerValidator | None = app.state.text_bearer_validator
        if validator is None:
            raise TextChannelError(503, "auth_unavailable", "no bearer check configured")
        try:
            return await validator.validate(token), token
        except TextUnauthorized:
            raise TextChannelError(401, "unauthorized") from None
        except AuthUnavailable:
            raise TextChannelError(503, "auth_unavailable") from None

    @app.post(TEXT_MESSAGES_PATH, response_model=None)
    async def concierge_message(request: Request) -> Response:
        """One typed message (or a tap on a card that came on this channel), answered as SSE."""
        settings = get_settings()
        try:
            if not settings.text_channel_enabled:
                raise TextChannelError(503, "text_disabled")
            user_id, token = await _caller(request)
            try:
                body: Any = await request.json()
            except ValueError:
                raise TextChannelError(400, "bad_request", "body must be JSON") from None
            parsed = parse_request(body, max_chars=settings.text_max_chars)
            bridge = app.state.brain_bridge
            if bridge is None:
                raise TextChannelError(503, "text_disabled", "no brain configured")
            history = app.state.history_client if settings.history_enabled else None
            channel: TextChannel = app.state.text_channel
            events = await channel.open(
                parsed,
                user_id=user_id,
                bearer_token=token,
                hints=hints(request),
                bridge=bridge,
                history=history,
            )
        except TextChannelError as error:
            return _refused(error)
        return EventSourceResponse(
            events,
            ping=int(getattr(app.state, "text_ping_seconds", ping_seconds)),
            ping_message_factory=_ping,
        )

    @app.post("/v1/concierge/conversations/{conversation_id}/end", status_code=202)
    async def end_conversation(conversation_id: str, request: Request) -> Response:
        """Best-effort, on leaving a chat: the brain releases a hold a text turn left armed."""
        try:
            if not get_settings().text_channel_enabled:
                raise TextChannelError(503, "text_disabled")
            _user_id, token = await _caller(request)
            canonical = canonical_uuid(conversation_id, "conversation_id")
        except TextChannelError as error:
            return _refused(error)
        bridge = app.state.brain_bridge
        if bridge is not None:
            try:
                await bridge.end_session(canonical, bearer_token=token)
            except Exception as exc:  # noqa: BLE001 -- a hold lapses on its own TTL
                logger.info("text channel: conversation end not delivered (%s)", type(exc).__name__)
        return Response(status_code=202)
