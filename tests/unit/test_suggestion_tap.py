"""Suggestion on tap (concierge-agent-parity FR-029..FR-031, T2.7 store part, T2.9).

Through the real assembly: ``create_app`` over ``build_graph`` with a ``StubBackend`` and a scripted
model, driven over HTTP + SSE, asserting what the model was shown, what the turn's words were and
how many holds were proposed. Plus the store and the push payload on their own.
"""

from __future__ import annotations

import base64
import json
import logging
import re
from collections.abc import Iterator
from datetime import UTC, datetime, timedelta
from typing import Any
from zoneinfo import ZoneInfo

import pytest
from fastapi.testclient import TestClient
from langchain_core.messages import AIMessage, HumanMessage, SystemMessage, ToolMessage
from langgraph.checkpoint.memory import InMemorySaver

from concierge.agent_ui.actions import TAP_WORDS_PREFIX
from concierge.api import create_app
from concierge.brain.graph import build_graph
from concierge.config import get_settings
from concierge.observability import conversation_log as conversation_log_module
from concierge.suggestions import (
    ATTRIBUTION_SECONDS,
    PUSH_TYPE,
    InMemorySuggestionStore,
    RedisSuggestionStore,
    Suggestion,
    SuggestionOption,
    is_suggestion_id,
    new_suggestion_id,
    push_payload,
    retention_seconds,
)
from concierge.tools.backend import StubBackend
from concierge.tools.contracts import Slot
from concierge.tools.principal import Principal

from ._a2ui import CAPS, card_kinds
from ._helpers import RecordingConversationLog

NOW = datetime(2026, 12, 11, 9, 0, tzinfo=UTC)
# QuickClips (biz_salon_2) is open from the location's tomorrow; 10:00 there is on the stub's grid.
START = datetime(2026, 12, 12, 10, 0, tzinfo=ZoneInfo("Australia/Brisbane"))
LIVE_MARK = "re-checked just now and is still free"
GONE_MARK = "That suggestion is no longer available; say so plainly and offer what is free now"


@pytest.fixture
def flags(monkeypatch: pytest.MonkeyPatch) -> Iterator[pytest.MonkeyPatch]:
    get_settings.cache_clear()
    yield monkeypatch
    get_settings.cache_clear()


@pytest.fixture
def taps_on(flags: pytest.MonkeyPatch) -> pytest.MonkeyPatch:
    flags.setenv("CONCIERGE_SUGGESTION_TAPS_ENABLED", "true")
    get_settings.cache_clear()
    return flags


def _suggestion(
    *, owner: str = "u1", expires_at: datetime | None = None, start: datetime = START
) -> Suggestion:
    return Suggestion(
        suggestion_id=new_suggestion_id(),
        owner_user_id=owner,
        routine="rebook_check",
        message="Due for a cut? QuickClips has Saturday 10am.",
        option=SuggestionOption(
            service="Men's Haircut",
            business_name="QuickClips",
            staff_name="Any stylist",
            start_at=start,
            price=30,
            currency="AUD",
            location_id="loc_bne_westend",
            business_id="biz_salon_2",
            service_id="svc_mens_cut",
            staff_id="staff_2_1",
        ),
        created_at=NOW - timedelta(minutes=5),
        expires_at=expires_at or NOW + timedelta(hours=2),
    )


class _SpyStore(InMemorySuggestionStore):
    def __init__(self) -> None:
        super().__init__()
        self.reads = 0

    async def get(self, suggestion_id: str) -> Suggestion | None:
        self.reads += 1
        return await super().get(suggestion_id)


class _TakenBackend(StubBackend):
    """The stub, with one slot gone (somebody else booked it)."""

    def __init__(self, taken: datetime, *, fail: bool = False) -> None:
        super().__init__(now=NOW)
        self.taken = taken
        self.fail = fail

    async def get_availability(self, *args: Any, **kwargs: Any) -> list[Slot]:
        if self.fail:
            raise RuntimeError("availability down")
        slots = await super().get_availability(*args, **kwargs)
        return [s for s in slots if s.start_at != self.taken]


def _system_text(messages: list[Any]) -> str:
    system = messages[0]
    assert isinstance(system, SystemMessage)
    if isinstance(system.content, str):
        return system.content
    return "\n".join(b.get("text", "") for b in system.content if isinstance(b, dict))


def _handle(text: str, field: str) -> str:
    found = re.search(rf"{field}=(h_[0-9a-f]+)", text)
    assert found, f"no {field} handle in the context: {text}"
    return found.group(1)


class TapModel:
    """Records every call; on the first call, optionally proposes a hold built from the handles
    the context block gave it (so the handles are proven to resolve end to end)."""

    def __init__(self, *, hold_from_context: datetime | None = None) -> None:
        self.hold_at = hold_from_context
        self.seen: list[list[Any]] = []
        self.holds = 0

    def factory(self, tier: Any, tools: Any) -> Any:
        outer = self

        class _Model:
            async def ainvoke(self, messages: Any, config: Any = None, **_: Any) -> AIMessage:
                outer.seen.append(list(messages))
                answered = any(isinstance(m, ToolMessage) for m in messages)
                if outer.hold_at is not None and not answered and len(outer.seen) == 1:
                    text = _system_text(list(messages))
                    outer.holds += 1
                    args = {
                        "business_id": _handle(text, "business_id"),
                        "location_id": _handle(text, "location_id"),
                        "service": "Men's Haircut",
                        "staff_name": "Any stylist",
                        "start_at": outer.hold_at.isoformat(),
                    }
                    return AIMessage(
                        content="",
                        tool_calls=[
                            {
                                "name": "hold_create_booking",
                                "args": args,
                                "id": "call_hold_s",
                                "type": "tool_call",
                            }
                        ],
                    )
                return AIMessage(content="That one has gone; Saturday 11am is free instead.")

        return _Model()


def _client(model: TapModel, store: Any, backend: StubBackend | None = None) -> TestClient:
    backend = backend or StubBackend(now=NOW)
    graph = build_graph(backend, checkpointer=InMemorySaver(), model_factory=model.factory)
    return TestClient(create_app(graph=graph, backend=backend, suggestions=store))


def _jwt(sub: str = "u1") -> str:
    def b64(d: dict) -> str:
        return base64.urlsafe_b64encode(json.dumps(d).encode()).decode().rstrip("=")

    return f"{b64({'alg': 'none', 'typ': 'JWT'})}.{b64({'sub': sub})}.sig"


HEADERS = {"Authorization": f"Bearer {_jwt()}"}


def _events(client: TestClient, body: dict) -> list[tuple[str, dict]]:
    out: list[tuple[str, dict]] = []
    with client.stream(
        "POST", "/v1/chat", headers=HEADERS, json={"a2ui_capabilities": CAPS, **body}
    ) as resp:
        assert resp.status_code == 200
        event = None
        for line in resp.iter_lines():
            if line.startswith("event:"):
                event = line.split(":", 1)[1].strip()
            elif line.startswith("data:") and event:
                out.append((event, json.loads(line.split(":", 1)[1].strip())))
                event = None
    return out


def _principal() -> Principal:
    return Principal(user_id="u1")


def _last_human(messages: list[Any]) -> str:
    return str([m for m in messages if isinstance(m, HumanMessage)][-1].content)


# --- TC-041: a live suggestion -----------------------------------------------------------------


async def test_tc041_live_tap_restates_it_and_a_yes_books_through_hold_and_confirm(
    taps_on: pytest.MonkeyPatch,
) -> None:
    store = _SpyStore()
    suggestion = _suggestion()
    await store.put(suggestion)
    model = TapModel(hold_from_context=START)
    backend = StubBackend(now=NOW)
    client = _client(model, store, backend)

    opened = _events(
        client, {"session_id": "s-tap", "message": "", "suggestion_id": suggestion.suggestion_id}
    )

    shown = _system_text(model.seen[0])
    assert LIVE_MARK in shown and "Men's Haircut at QuickClips, with Any stylist" in shown
    assert "ask for a yes" in shown and "hold_create_booking" in shown
    # Handles only: the raw ids the suggestion stores never reach the model.
    assert "biz_salon_2" not in shown and "loc_bne_westend" not in shown
    # The tap is the caller's pick of that exact slot, as a time-card Hold tap would be.
    assert _last_human(model.seen[0]).startswith(TAP_WORDS_PREFIX)
    assert START.isoformat() in _last_human(model.seen[0])
    # The normal gate: the hold is proposed once and confirmation is asked for; nothing booked.
    assert model.holds == 1
    confirm = [d for e, d in opened if e == "confirm"]
    assert len(confirm) == 1 and confirm[0]["type"] == "confirm_booking"
    assert not [b for b in await backend.my_bookings(_principal()) if b.service == "Men's Haircut"]

    yes = _events(client, {"session_id": "s-tap", "message": "yes"})
    assert "BookingSummary" in card_kinds([d for e, d in yes if e == "action"]), yes
    booked = await backend.my_bookings(_principal())
    assert [b.start_at for b in booked if b.business_id == "biz_salon_2"] == [START]
    assert model.holds == 1
    assert store.reads == 1  # the yes turn answered the gate; the suggestion was not read again


# --- FR-034: tap and booking attributable to the suggestion -----------------------------------


async def test_fr034_the_tap_the_hold_and_the_booking_are_recorded_against_the_suggestion(
    taps_on: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    recording = RecordingConversationLog()
    taps_on.setattr(conversation_log_module, "_log", recording)
    caplog.set_level(logging.INFO)
    store = _SpyStore()
    suggestion = _suggestion()
    sid = suggestion.suggestion_id
    await store.put(suggestion)
    backend = StubBackend(now=NOW)
    client = _client(TapModel(hold_from_context=START), store, backend)

    _events(client, {"session_id": "s-attr", "message": "", "suggestion_id": sid})
    _events(client, {"session_id": "s-attr", "message": "yes"})

    assert [
        b.start_at
        for b in await backend.my_bookings(_principal())
        if b.business_id == "biz_salon_2"
    ] == [START]
    (tap,) = recording.events(event="suggestion_tap")
    assert (tap["outcome"], tap["suggestion_id"]) == ("live", sid)
    assert tap["session_id"] == "s-attr" and tap["thread_id"] == "u1:s-attr"
    # The hold proposed on the tap turn and the booking the next turn's yes confirmed both carry
    # the suggestion id, so "booked from a suggestion" is a count over the records.
    (proposed,) = recording.events(event="hold_proposed")
    (committed,) = recording.events(event="hold_committed")
    assert proposed["suggestion_id"] == sid and committed["suggestion_id"] == sid
    assert committed["turn_id"] != proposed["turn_id"], "the yes was its own turn"
    # The application log lines too: ids only, the suggestion's and the conversation's.
    flow = [r.getMessage() for r in caplog.records if r.getMessage().startswith("call_flow ")]
    for event in ("suggestion_tap", "hold_proposed", "hold_committed"):
        line = next(text for text in flow if f"event={event} " in text)
        assert f"suggestion_id={sid}" in line, line
    tap_line = next(text for text in flow if "event=suggestion_tap " in text)
    # Never the thread id or the user: the thread id names the user.
    assert "session_id=s-attr" in tap_line and "u1:s-attr" not in tap_line
    assert "user_id=" not in tap_line and "thread_id=" not in tap_line
    resolved = [r.getMessage() for r in caplog.records if "suggestion tap: live" in r.getMessage()]
    assert resolved and sid in resolved[0] and "s-attr" in resolved[0]


async def test_fr034_a_conversation_no_suggestion_opened_records_no_suggestion_id(
    taps_on: pytest.MonkeyPatch,
) -> None:
    recording = RecordingConversationLog()
    taps_on.setattr(conversation_log_module, "_log", recording)
    client = _client(TapModel(), _SpyStore())
    _events(client, {"session_id": "s-plain", "message": "hi"})
    assert recording.records and not [r for r in recording.records if "suggestion_id" in r]


# --- D10: a suggestion that moves a booking ---------------------------------------------------


class MoveModel:
    """On the first call, proposes the hold the context asks for: a ``hold_reschedule_booking``
    from the booking handle and new time the block gave it, or a ``hold_create_booking`` when the
    block asks for that (so a reschedule tap that came out as a create would show)."""

    def __init__(self) -> None:
        self.seen: list[list[Any]] = []
        self.proposed: list[str] = []

    def factory(self, tier: Any, tools: Any) -> Any:
        outer = self

        class _Model:
            async def ainvoke(self, messages: Any, config: Any = None, **_: Any) -> AIMessage:
                outer.seen.append(list(messages))
                answered = any(isinstance(m, ToolMessage) for m in messages)
                text = _system_text(list(messages))
                if len(outer.seen) > 1 or answered or "suggestion the caller tapped" not in text:
                    return AIMessage(content="Done.")
                if "hold_reschedule_booking" in text and "booking_ref=" in text:
                    name = "hold_reschedule_booking"
                    args: dict[str, Any] = {
                        "booking_ref": _handle(text, "booking_ref"),
                        "new_start_at": START.isoformat(),
                    }
                else:
                    name = "hold_create_booking"
                    args = {
                        "business_id": _handle(text, "business_id"),
                        "location_id": _handle(text, "location_id"),
                        "service": "Men's Haircut",
                        "staff_name": "Any stylist",
                        "start_at": START.isoformat(),
                    }
                outer.proposed.append(name)
                return AIMessage(
                    content="",
                    tool_calls=[{"name": name, "args": args, "id": "call_s", "type": "tool_call"}],
                )

        return _Model()


def _seeded_move(backend: StubBackend, *, owner: str = "caller", user_id: str = "u1") -> str:
    """An upcoming QuickClips booking two days after the suggested time; its ref."""
    booking = backend.seed_booking(
        owner=owner,  # type: ignore[arg-type]
        business_id="biz_salon_2",
        location_id="loc_bne_westend",
        service="Men's Haircut",
        staff_name="Any stylist",
        start_at=START + timedelta(days=2),
        user_id=user_id,
    )
    return booking.booking_ref


def _move_suggestion(ref: str) -> Suggestion:
    base = _suggestion()
    return base.model_copy(
        update={
            "routine": "slot_opened",
            "message": "A spot opened earlier at QuickClips, Saturday 10am. Move your cut?",
            "option": base.option.model_copy(update={"reschedule_of": ref}),
        }
    )


async def test_a_reschedule_suggestion_tap_holds_a_reschedule_and_a_yes_moves_it_once(
    taps_on: pytest.MonkeyPatch,
) -> None:
    backend = StubBackend(now=NOW)
    ref = _seeded_move(backend)
    store = _SpyStore()
    suggestion = _move_suggestion(ref)
    await store.put(suggestion)
    model = MoveModel()
    client = _client(model, store, backend)  # type: ignore[arg-type]

    opened = _events(
        client, {"session_id": "s-move", "message": "", "suggestion_id": suggestion.suggestion_id}
    )

    shown = _system_text(model.seen[0])
    assert LIVE_MARK in shown and "moves a booking they already have" in shown
    assert "hold_reschedule_booking" in shown and "Never propose hold_create_booking" in shown
    assert ref not in shown and "biz_salon_2" not in shown, "handles only"
    tap = _last_human(model.seen[0])
    assert tap.startswith(TAP_WORDS_PREFIX) and START.isoformat() in tap
    assert _handle(shown, "booking_ref") in tap and ref not in tap
    assert model.proposed == ["hold_reschedule_booking"]
    # The gate held it (the tap is the caller's pick of the time) and asks for the yes.
    confirm = [d for e, d in opened if e == "confirm"]
    assert len(confirm) == 1, opened
    (held,) = backend._holds.values()
    assert held[1].action.value == "reschedule"
    moving = [b for b in await backend.my_bookings(_principal()) if b.booking_ref == ref]
    assert [b.start_at for b in moving] == [START + timedelta(days=2)], "nothing moved yet"

    yes = _events(client, {"session_id": "s-move", "message": "yes"})

    assert not [e for e, _ in yes if e == "error"], yes
    mine = [b for b in await backend.my_bookings(_principal()) if b.business_id == "biz_salon_2"]
    assert [b.start_at for b in mine] == [START], "moved earlier, and no second booking"
    assert model.proposed == ["hold_reschedule_booking"], "proposed once"
    assert store.reads == 1


@pytest.mark.parametrize("case", ["someone_elses", "unknown", "not_later"])
async def test_a_reschedule_suggestion_whose_booking_is_not_the_callers_is_gone(
    taps_on: pytest.MonkeyPatch, case: str
) -> None:
    backend = StubBackend(now=NOW)
    if case == "someone_elses":
        ref = _seeded_move(backend, owner="other", user_id="someone-else")
    elif case == "unknown":
        ref = "SQ_NOPE"
    else:
        ref = backend.seed_booking(
            owner="caller",
            business_id="biz_salon_2",
            location_id="loc_bne_westend",
            service="Men's Haircut",
            start_at=START - timedelta(hours=2),  # still to come, but before the slot
            user_id="u1",
        ).booking_ref
    store = _SpyStore()
    suggestion = _move_suggestion(ref)
    await store.put(suggestion)
    model = MoveModel()
    client = _client(model, store, backend)  # type: ignore[arg-type]

    turn = _events(
        client,
        {"session_id": f"s-{case}", "message": "hi", "suggestion_id": suggestion.suggestion_id},
    )

    shown = _system_text(model.seen[0])
    assert GONE_MARK in shown and "the booking it would have moved" in shown
    assert LIVE_MARK not in shown and "booking_ref=" not in shown and ref not in shown
    assert _last_human(model.seen[0]) == "hi", "no tap words: nothing was picked"
    assert not [e for e, _ in turn if e == "confirm"]
    assert not backend._holds


class _BookingsDown(StubBackend):
    """The stub, with the caller's bookings unreadable (availability still answers)."""

    async def my_bookings(self, *args: Any, **kwargs: Any) -> Any:
        raise RuntimeError("bookings down")


class _CreateAnyway:
    """Ignores the block and proposes a new booking at the suggested slot from its handles."""

    def __init__(self) -> None:
        self.seen: list[list[Any]] = []
        self.holds = 0

    def factory(self, tier: Any, tools: Any) -> Any:
        outer = self

        class _Model:
            async def ainvoke(self, messages: Any, config: Any = None, **_: Any) -> AIMessage:
                outer.seen.append(list(messages))
                if any(isinstance(m, ToolMessage) for m in messages) or outer.holds:
                    return AIMessage(content="I could not check that booking just now.")
                text = _system_text(list(messages))
                outer.holds += 1
                args = {
                    "business_id": _handle(text, "business_id"),
                    "location_id": _handle(text, "location_id"),
                    "service": "Men's Haircut",
                    "staff_name": "Any stylist",
                    "start_at": START.isoformat(),
                }
                call = {
                    "name": "hold_create_booking",
                    "args": args,
                    "id": "c1",
                    "type": "tool_call",
                }
                return AIMessage(content="", tool_calls=[call])

        return _Model()


async def test_a_reschedule_tap_whose_booking_cannot_be_read_offers_neither_move_nor_new(
    taps_on: pytest.MonkeyPatch,
) -> None:
    backend = _BookingsDown(now=NOW)
    store = _SpyStore()
    suggestion = _move_suggestion("SQ_S001")
    await store.put(suggestion)
    model = _CreateAnyway()
    client = _client(model, store, backend)  # type: ignore[arg-type]

    turn = _events(
        client,
        {"session_id": "s-unread", "message": "hi", "suggestion_id": suggestion.suggestion_id},
    )

    shown = _system_text(model.seen[0])
    assert "would have moved one of their bookings earlier" in shown
    assert "The booking could not be checked: do not propose moving it" in shown
    assert "do not book a new one from this suggestion" in shown and "my_bookings" in shown
    assert LIVE_MARK not in shown and "booking_ref=" not in shown and "SQ_S001" not in shown
    # No tap words: nothing in the turn is the caller's pick, so the create is refused.
    assert _last_human(model.seen[0]) == "hi"
    assert model.holds == 1
    assert not [e for e, _ in turn if e == "confirm"]
    assert not backend._holds
    refused = [m for m in model.seen[-1] if isinstance(m, ToolMessage)]
    assert refused and str(refused[0].content).startswith("Not held")


# --- TC-042: expired, or the slot taken --------------------------------------------------------


@pytest.mark.parametrize("why", ["expired", "taken"])
async def test_tc042_a_gone_suggestion_is_said_to_be_gone_and_never_held(
    taps_on: pytest.MonkeyPatch, why: str
) -> None:
    store = _SpyStore()
    if why == "expired":
        suggestion = _suggestion(expires_at=NOW - timedelta(minutes=1))
        backend: StubBackend = StubBackend(now=NOW)
    else:
        suggestion = _suggestion()
        backend = _TakenBackend(START)
    await store.put(suggestion)
    # A model that ignores the context and proposes the stale time anyway.
    model = TapModel(hold_from_context=START)
    client = _client(model, store, backend)

    turn = _events(
        client,
        {"session_id": f"s-{why}", "message": "Show me", "suggestion_id": suggestion.suggestion_id},
    )

    shown = _system_text(model.seen[0])
    assert GONE_MARK in shown and "Never propose or hold the stale time" in shown
    assert ("it has expired" in shown) is (why == "expired")
    assert ("no longer free" in shown) is (why == "taken")
    assert LIVE_MARK not in shown and "biz_salon_2" not in shown
    # Not a tap on the slot: the caller's own words stay the turn, so the stale time is no pick.
    assert _last_human(model.seen[0]) == "Show me"
    # The gate refused the stale hold before any hold existed: no confirmation asked.
    assert model.holds == 1
    assert not [e for e, _ in turn if e == "confirm"]
    assert not backend._holds
    refused = [m for m in model.seen[-1] if isinstance(m, ToolMessage)]
    assert refused and str(refused[0].content).startswith("Not held")


async def test_a_slot_that_cannot_be_rechecked_is_never_offered_as_free(
    taps_on: pytest.MonkeyPatch,
) -> None:
    store = _SpyStore()
    suggestion = _suggestion()
    await store.put(suggestion)
    model = TapModel()
    client = _client(model, store, _TakenBackend(START, fail=True))

    _events(
        client, {"session_id": "s-unc", "message": "hi", "suggestion_id": suggestion.suggestion_id}
    )

    shown = _system_text(model.seen[0])
    assert "could not be re-checked" in shown and "Do not propose it as free" in shown
    assert LIVE_MARK not in shown
    assert _last_human(model.seen[0]) == "hi"


# --- ignored: not the caller's, unknown, malformed, flag off, gate armed ------------------------


@pytest.mark.parametrize("case", ["not_owner", "unknown", "malformed"])
async def test_a_suggestion_that_is_not_the_callers_is_ignored(
    taps_on: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture, case: str
) -> None:
    store = _SpyStore()
    suggestion = _suggestion(owner="someone-else")
    await store.put(suggestion)
    sid = {
        "not_owner": suggestion.suggestion_id,
        "unknown": new_suggestion_id(),
        "malformed": "../../etc",
    }[case]
    model = TapModel(hold_from_context=None)
    client = _client(model, store)

    with caplog.at_level(logging.INFO, logger="concierge.api.suggestion_tap"):
        _events(client, {"session_id": f"s-{case}", "message": "hi", "suggestion_id": sid})

    shown = _system_text(model.seen[0])
    assert "suggestion the caller tapped" not in shown.lower()
    assert "QuickClips" not in shown
    assert _last_human(model.seen[0]) == "hi"
    assert store.reads == (0 if case == "malformed" else 1)
    logged = " ".join(r.getMessage() for r in caplog.records)
    assert "suggestion tap ignored" in logged
    # An opaque reason only: never the owner, the caller or the id.
    assert "someone-else" not in logged and sid not in logged and "u1" not in logged


async def test_the_flag_off_ignores_the_field_and_reads_nothing(flags: pytest.MonkeyPatch) -> None:
    store = _SpyStore()
    suggestion = _suggestion()
    await store.put(suggestion)
    model = TapModel()
    client = _client(model, store)

    _events(
        client, {"session_id": "s-off", "message": "hi", "suggestion_id": suggestion.suggestion_id}
    )

    assert store.reads == 0
    assert "QuickClips" not in _system_text(model.seen[0])
    assert _last_human(model.seen[0]) == "hi"


async def test_an_armed_gate_is_resumed_and_the_suggestion_ignored(
    taps_on: pytest.MonkeyPatch,
) -> None:
    store = _SpyStore()
    first = _suggestion()
    await store.put(first)
    model = TapModel(hold_from_context=START)
    backend = StubBackend(now=NOW)
    client = _client(model, store, backend)
    opened = _events(
        client, {"session_id": "s-gate", "message": "", "suggestion_id": first.suggestion_id}
    )
    assert [e for e, _ in opened if e == "confirm"]

    # A second tap arrives while that hold's confirmation is pending: the yes answers the gate.
    other = _suggestion(start=START + timedelta(hours=1))
    await store.put(other)
    calls = len(model.seen)
    yes = _events(
        client, {"session_id": "s-gate", "message": "yes", "suggestion_id": other.suggestion_id}
    )

    assert "BookingSummary" in card_kinds([d for e, d in yes if e == "action"])
    assert store.reads == 1
    # Whatever the model saw after the yes carried no suggestion context.
    assert all(LIVE_MARK not in _system_text(m) for m in model.seen[calls:])
    booked = await backend.my_bookings(_principal())
    assert [b.start_at for b in booked if b.business_id == "biz_salon_2"] == [START]


# --- TC-040: the push payload ------------------------------------------------------------------


def test_tc040_push_payload_carries_the_type_and_suggestion_id_only() -> None:
    suggestion = _suggestion()
    payload = push_payload(suggestion)
    assert payload == {"type": PUSH_TYPE, "suggestion_id": suggestion.suggestion_id}
    assert PUSH_TYPE == "concierge_suggestion"
    # The id is random, so it may contain any short substring ("u1" included) by chance: check it
    # is exactly the opaque id issued, then scan everything else in the payload with the id masked.
    assert is_suggestion_id(payload["suggestion_id"])
    dumped = json.dumps({**payload, "suggestion_id": "<opaque id>"})
    for leaked in (
        "u1",
        "biz_salon_2",
        "loc_bne_westend",
        "staff_2_1",
        "svc_mens_cut",
        "QuickClips",
    ):
        assert leaked not in dumped


def test_suggestion_ids_are_opaque_and_unguessable() -> None:
    ids = {new_suggestion_id() for _ in range(200)}
    assert len(ids) == 200
    assert all(is_suggestion_id(i) and len(i) >= 32 for i in ids)
    assert not is_suggestion_id("short") and not is_suggestion_id("../x" * 8)
    assert not is_suggestion_id(None)


# --- the store: TTL = expiry + 24 h ------------------------------------------------------------


async def test_in_memory_store_keeps_a_suggestion_until_expiry_plus_a_day() -> None:
    clock = [1000.0]
    store = InMemorySuggestionStore(clock=lambda: clock[0])
    suggestion = _suggestion(expires_at=datetime.now(UTC) + timedelta(hours=2))
    await store.put(suggestion)
    assert await store.get(suggestion.suggestion_id) == suggestion
    clock[0] += 2 * 3600 + ATTRIBUTION_SECONDS - 60
    assert await store.get(suggestion.suggestion_id) == suggestion
    clock[0] += 120
    assert await store.get(suggestion.suggestion_id) is None
    await store.put(suggestion, ttl_seconds=5)
    clock[0] += 6
    assert await store.get(suggestion.suggestion_id) is None


def test_retention_is_expiry_plus_a_day_and_never_zero() -> None:
    suggestion = _suggestion()
    assert retention_seconds(suggestion, NOW) == 2 * 3600 + ATTRIBUTION_SECONDS
    long_gone = NOW + timedelta(days=3)
    assert retention_seconds(suggestion, long_gone) == 1


class _FakeRedis:
    def __init__(self) -> None:
        self.data: dict[str, str] = {}
        self.ex: dict[str, int] = {}

    async def set(self, key: str, value: str, ex: int | None = None) -> None:
        self.data[key] = value
        self.ex[key] = ex or 0

    async def get(self, key: str) -> str | None:
        return self.data.get(key)


async def test_redis_store_writes_suggestion_key_with_the_ttl() -> None:
    redis = _FakeRedis()
    store = RedisSuggestionStore(redis)
    suggestion = _suggestion(expires_at=datetime.now(UTC) + timedelta(hours=24))
    await store.put(suggestion)
    key = f"suggestion:{suggestion.suggestion_id}"
    assert set(redis.data) == {key}
    assert abs(redis.ex[key] - (24 * 3600 + ATTRIBUTION_SECONDS)) <= 5
    assert await store.get(suggestion.suggestion_id) == suggestion
    await store.put(suggestion, ttl_seconds=60)
    assert redis.ex[key] == 60
    redis.data[key] = "not json"
    assert await store.get(suggestion.suggestion_id) is None
    assert await store.get(new_suggestion_id()) is None
