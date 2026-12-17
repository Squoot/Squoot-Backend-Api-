"""``voice_preload`` — the realtime preload fetch + seed-item shaping (`realtime-voice-front` #96,
FR-003/FR-004/FR-005/FR-006).

No real network: :func:`fetch_voice_context` is driven against a minimal fake
``aiohttp.ClientSession`` that implements exactly the ``get(...)`` async-context-manager shape this
module calls, so these tests exercise the real HTTP-shaping/parsing logic without touching sockets.
"""

from __future__ import annotations

import json
from typing import Any

import pytest

from concierge.voice_preload import (
    VoiceContextBookingPreload,
    VoicePreload,
    build_seed_conversation_items,
    fetch_voice_context,
    realtime_voice_instructions,
)


class _FakeResponse:
    def __init__(self, status: int, body: Any) -> None:
        self.status = status
        self._body = body

    async def json(self) -> Any:
        if isinstance(self._body, Exception):
            raise self._body
        return self._body

    async def __aenter__(self) -> _FakeResponse:
        return self

    async def __aexit__(self, *_exc: object) -> None:
        return None


class _FakeSession:
    """Records the request it was given and returns a scripted response."""

    def __init__(self, response: _FakeResponse | Exception) -> None:
        self._response = response
        self.calls: list[dict[str, Any]] = []

    def get(self, url: str, *, headers: dict[str, str], timeout: Any) -> Any:
        self.calls.append({"url": url, "headers": headers, "timeout": timeout})
        if isinstance(self._response, Exception):
            raise self._response
        return self._response


# --- fetch_voice_context: happy path, auth shape, and every degrade-to-None path -----------------


async def test_fetch_voice_context_parses_identity_and_bookings() -> None:
    session = _FakeSession(
        _FakeResponse(
            200,
            {
                "display_name": "Radik",
                "bookings": [
                    {
                        "booking_ref": "SQ_0001",
                        "business_name": "Sharp and Co.",
                        "service": "Men's Haircut",
                        "start_at": "2026-07-17T15:00:00+00:00",
                        "status": "confirmed",
                    }
                ],
            },
        )
    )

    result = await fetch_voice_context(session, "http://concierge.test", access_token="tok-1")

    assert result == VoicePreload(
        display_name="Radik",
        bookings=(
            VoiceContextBookingPreload(
                booking_ref="SQ_0001",
                business_name="Sharp and Co.",
                service="Men's Haircut",
                start_at="2026-07-17T15:00:00+00:00",
                status="confirmed",
            ),
        ),
    )


async def test_fetch_voice_context_sends_only_the_access_token_never_a_subject_claim() -> None:
    """FR-004: this module carries the opaque bearer token forward — never anything shaped like an
    identity claim, a subject, a role, or a scope."""
    session = _FakeSession(_FakeResponse(200, {"display_name": None, "bookings": []}))

    await fetch_voice_context(session, "http://concierge.test", access_token="tok-secret")

    assert len(session.calls) == 1
    call = session.calls[0]
    assert call["url"] == "http://concierge.test/v1/voice/context"
    assert call["headers"] == {"Authorization": "Bearer tok-secret"}


async def test_fetch_voice_context_returns_none_on_non_200() -> None:
    session = _FakeSession(_FakeResponse(401, {"detail": "missing bearer credential"}))

    result = await fetch_voice_context(session, "http://concierge.test", access_token="bad")

    assert result is None


async def test_fetch_voice_context_returns_none_on_connection_failure() -> None:
    import aiohttp

    session = _FakeSession(aiohttp.ClientConnectionError("refused"))

    result = await fetch_voice_context(session, "http://concierge.test", access_token="tok")

    assert result is None


async def test_fetch_voice_context_returns_none_on_malformed_body() -> None:
    session = _FakeSession(_FakeResponse(200, json.JSONDecodeError("bad", "x", 0)))

    result = await fetch_voice_context(session, "http://concierge.test", access_token="tok")

    assert result is None


async def test_fetch_voice_context_returns_none_when_body_is_not_an_object() -> None:
    session = _FakeSession(_FakeResponse(200, ["not", "an", "object"]))

    result = await fetch_voice_context(session, "http://concierge.test", access_token="tok")

    assert result is None


async def test_fetch_voice_context_drops_malformed_booking_entries() -> None:
    """A booking entry missing a required field is dropped rather than crashing the whole fetch —
    the endpoint is trusted but this is still an untrusted-boundary parse."""
    session = _FakeSession(
        _FakeResponse(
            200,
            {
                "display_name": "Radik",
                "bookings": [
                    {"booking_ref": "SQ_0001"},  # missing service/start_at/status
                    {
                        "booking_ref": "SQ_0002",
                        "business_name": None,
                        "service": "Wash & Cut",
                        "start_at": "2026-07-18T10:00:00+00:00",
                        "status": "pending",
                    },
                ],
            },
        )
    )

    result = await fetch_voice_context(session, "http://concierge.test", access_token="tok")

    assert result is not None
    assert len(result.bookings) == 1
    assert result.bookings[0].booking_ref == "SQ_0002"


# --- build_seed_conversation_items: instructions + preload shaping (T-005/T-009/T-045) -----------


def test_realtime_voice_instructions_are_the_realtime_voice_prompt() -> None:
    """T-009, amended: the realtime agent has its OWN prompt, no longer the cascade's.

    This used to assert byte-identity with `CONCIERGE_VOICE_SYSTEM_PROMPT`. That held while both
    prompts served one purpose and became the thing preventing a usable voice prompt: the rendered
    cascade prompt had reached 4,349 tokens, most of it justification a model does not need read
    aloud to it, and a realtime agent gets stiffer as the prompt grows. `brain/voice_prompt.py`
    replaced it with a ~1,600-token prompt in OpenAI's published voice-agent structure.

    The assertion that matters did not disappear, it moved: `tests/unit/test_voice_prompt.py`
    holds that every incident-backed rule still appears in the voice prompt, which is what
    byte-identity was really protecting. Sameness was the mechanism; surviving safety rules were
    the point.
    """
    from concierge.brain.voice_prompt import REALTIME_VOICE_SYSTEM_PROMPT

    assert realtime_voice_instructions() == REALTIME_VOICE_SYSTEM_PROMPT


def test_seed_items_first_item_carries_the_exact_instructions_as_system() -> None:
    from pipecat.services.openai.realtime.events import ConversationItem

    items = build_seed_conversation_items(None, instructions="THE EXACT PROMPT TEXT")

    assert isinstance(items[0], ConversationItem)
    assert items[0].role == "system"
    assert items[0].content is not None
    assert items[0].content[0].text == "THE EXACT PROMPT TEXT"


def test_seed_items_with_no_preload_seeds_only_instructions() -> None:
    """Context-endpoint-unavailable path: no preload item at all, never a placeholder claiming
    identity or bookings that were never fetched."""
    items = build_seed_conversation_items(None, instructions="prompt")

    assert len(items) == 1


def test_seed_items_carry_the_callers_name_and_upcoming_bookings() -> None:
    """T-005: the seeded payload (the SECOND item, role=user) states the caller's name and their
    upcoming bookings."""
    preload = VoicePreload(
        display_name="Radik",
        bookings=(
            VoiceContextBookingPreload(
                booking_ref="SQ_0001",
                business_name="Sharp and Co.",
                service="Men's Haircut",
                start_at="2026-07-17T15:00:00+00:00",
                status="confirmed",
            ),
        ),
    )

    items = build_seed_conversation_items(preload, instructions="prompt")

    assert len(items) == 2
    user_item = items[1]
    assert user_item.role == "user"
    assert user_item.content is not None
    text = user_item.content[0].text
    assert text is not None
    assert "Radik" in text
    assert "Men's Haircut" in text
    assert "Sharp and Co." in text


def test_seed_items_caller_with_no_bookings_names_them_with_no_booking_claim() -> None:
    """T-045/EC-008: greeted by name, explicitly told there are no upcoming bookings — never silent
    on the point, which is what would let the model invent one."""
    preload = VoicePreload(display_name="Radik", bookings=())

    items = build_seed_conversation_items(preload, instructions="prompt")

    user_item = items[1]
    text = user_item.content[0].text
    assert text is not None
    assert "Radik" in text
    assert "no upcoming bookings" in text.lower()
    # Never fabricated: no booking reference, service name, or business name appears from nowhere.
    assert "SQ_" not in text


def test_seed_items_payload_contains_no_price_or_availability_field() -> None:
    """T-008-adjacent (same hazard, asserted at the seed-item text level): the rendered preload
    text contains no price/slot vocabulary — paired with a positive control showing the substring
    check itself can fail.
    """
    preload = VoicePreload(
        display_name="Radik",
        bookings=(
            VoiceContextBookingPreload(
                booking_ref="SQ_0001",
                business_name="Sharp and Co.",
                service="Men's Haircut",
                start_at="2026-07-17T15:00:00+00:00",
                status="confirmed",
            ),
        ),
    )

    items = build_seed_conversation_items(preload, instructions="prompt")
    text = items[1].content[0].text
    assert text is not None

    banned = ("price", "$", "available", "slot")
    for word in banned:
        assert word not in text.lower()

    # Positive control: the identical check against text that DOES contain a banned word must fail.
    poisoned_text = text + " The price is $45."
    with pytest.raises(AssertionError):
        for word in banned:
            assert word not in poisoned_text.lower()
