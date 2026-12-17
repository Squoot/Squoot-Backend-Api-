"""The caller picks; the concierge never does (`voice-gateway-relay-only` FR-030, FR-031, FR-032,
EC-008; TC-021, TC-022, TC-023, TC-047).

Three layers, each proved to fail without its code:

- the option cards the brain sends by code when a booking ask has more than one service or time;
- the hold guard in ``gate``: a ``hold_create_booking`` whose service or start time the caller
  neither tapped on a card nor named in their own words is refused, and a reschedule's new time
  likewise;
- the prompt rules that tell the model what the guard enforces.

The graph is driven with a scripted model through ``build_graph(model_factory=...)``; nothing
reaches a network.
"""

from __future__ import annotations

import json
import logging
from datetime import UTC, datetime, timedelta, timezone
from typing import Any

import pytest
from fastapi.testclient import TestClient
from langchain_core.messages import AIMessage, HumanMessage, ToolMessage
from langgraph.checkpoint.memory import InMemorySaver

from concierge.agent_ui.actions import (
    TAP_WORDS_PREFIX,
    action_words,
    parse_action_words,
    read_renderer_message,
)
from concierge.agent_ui.cards import PICK_SERVICE_ACTION_NAME, service_menu
from concierge.api import create_app
from concierge.brain.caller_pick import (
    named_services,
    refusal_for_hold,
    spoken_clock_times,
)
from concierge.brain.graph import build_graph
from concierge.brain.prompt_rules import RULES, rule_by_id
from concierge.memory import thread_id
from concierge.tools.backend import StubBackend
from concierge.tools.contracts import Booking, BookingStatus
from concierge.tools.handles import _handle_for
from concierge.tools.principal import PRINCIPAL_CONFIG_KEY, Principal

from ._a2ui import CAPS, card_kinds, components, ordinary
from .test_agent_ui_cards import HOLD, LOCATED, NOW, SEARCH, SLOT, _actions, _client, _events
from .test_conversation_log_agents import StreamingScriptedModel

USER = Principal(user_id="u1")
SLOT_TEXT = SLOT.isoformat()  # 15:00 on the 17th, offset +00:00
HOLD_CALL = HOLD
MENS = "Men's Haircut"
BEARD = "Haircut & Beard Trim"


class ScriptedModel:
    """A stand-in for the real model: replays a fixed list of replies, counting its calls."""

    def __init__(self, responses: list[AIMessage]) -> None:
        self._responses = list(responses)
        self.calls = 0
        self.seen: list[Any] = []

    async def ainvoke(self, messages: Any, config: Any = None, **kwargs: Any) -> AIMessage:
        self.calls += 1
        self.seen.append(messages)
        if self._responses:
            return self._responses.pop(0)
        return AIMessage(content="Anything else I can help with?")


def _config(thread: str) -> dict:
    return {"configurable": {PRINCIPAL_CONFIG_KEY: USER, "thread_id": thread}}


def _hold(**args: Any) -> dict:
    return {**HOLD_CALL, "args": {**HOLD_CALL["args"], **args}}


async def _run(
    caller: list[Any], call: dict, thread: str = "u1:pick", *, backend: StubBackend | None = None
) -> tuple[dict, StubBackend, ScriptedModel]:
    """One turn: the caller's messages are the thread so far; the model proposes ``call``."""
    backend = backend if backend is not None else StubBackend(now=NOW)
    model = ScriptedModel([AIMessage(content="", tool_calls=[call])])
    graph = build_graph(
        backend, checkpointer=InMemorySaver(), model_factory=lambda tier, tools: model
    )
    result = await graph.ainvoke(
        {"messages": caller, "pending_confirmation": None}, config=_config(thread)
    )
    return result, backend, model


def _tap(name: str, **context: Any) -> HumanMessage:
    """A tap on a card, as the API turns it into the caller's turn (FR-022)."""
    return HumanMessage(content=action_words(read_renderer_message(ordinary(name, **context))))


def _slot_tap(start: datetime = SLOT, staff: str = "h_staff") -> HumanMessage:
    return _tap("hold_slot", staff_id=staff, venue="Sharp", slotId=f"{staff}@{start.isoformat()}")


def _service_tap(service: str = MENS) -> HumanMessage:
    return _tap(PICK_SERVICE_ACTION_NAME, business_id="h_biz", service=service)


def _refusal(result: dict, call_id: str = "call_hold") -> str:
    return next(
        str(m.content)
        for m in result["messages"]
        if isinstance(m, ToolMessage) and m.tool_call_id == call_id
    )


def _held(result: dict) -> bool:
    return "__interrupt__" in result


# --- TC-023 / FR-032: the hold guard ----------------------------------------------------------


async def test_tc023_a_hold_with_no_caller_pick_is_refused_and_nothing_is_held() -> None:
    result, backend, model = await _run([], HOLD_CALL)

    assert not _held(result)
    assert backend._holds == {}, "no hold may exist for a service and time nobody picked"
    assert result["pending_confirmation"] is None
    assert "show" in _refusal(result).lower()
    assert model.calls == 2, "the model reads the refusal in the same turn and can recover"


async def test_tc022_a_time_the_caller_never_named_is_refused() -> None:
    """The dev call of 2026-11-30: Wed 09:30 was proposed with no caller turn that named a time."""
    caller = [HumanMessage(content=f"book me a {MENS}")]

    result, backend, _ = await _run(caller, HOLD_CALL)

    assert not _held(result) and backend._holds == {}
    text = _refusal(result)
    assert "time" in text and "service" not in text.split("Not held")[1].split(".")[0]


async def test_a_service_the_caller_never_named_is_refused() -> None:
    """The dev call of 2026-11-30: Pet Grooming was booked instead of the named service."""
    caller = [HumanMessage(content="can you do me at 3pm tomorrow")]

    result, backend, _ = await _run(caller, HOLD_CALL)

    assert not _held(result) and backend._holds == {}
    assert "service" in _refusal(result)


async def test_a_service_and_a_time_named_in_the_callers_words_are_held() -> None:
    caller = [HumanMessage(content=f"I would like a {MENS} at 3pm please")]

    result, backend, _ = await _run(caller, HOLD_CALL)

    assert _held(result)
    assert len(backend._holds) == 1


async def test_tc023_the_service_and_time_the_caller_tapped_are_held() -> None:
    caller = [HumanMessage(content="book me a haircut"), _service_tap(), _slot_tap()]

    result, backend, _ = await _run(caller, HOLD_CALL)

    assert _held(result)
    assert len(backend._holds) == 1


async def test_tc023_a_different_time_than_the_one_tapped_is_refused() -> None:
    caller = [_service_tap(), _slot_tap(SLOT + timedelta(hours=1))]

    result, backend, _ = await _run(caller, HOLD_CALL)

    assert not _held(result) and backend._holds == {}
    assert "time" in _refusal(result)


async def test_tc023_a_different_service_than_the_one_tapped_is_refused() -> None:
    caller = [_service_tap(BEARD), _slot_tap()]

    result, backend, _ = await _run(caller, HOLD_CALL)

    assert not _held(result) and backend._holds == {}
    assert "service" in _refusal(result)


async def test_a_tapped_time_in_another_offset_is_the_same_instant() -> None:
    """The slot's id carries the venue's own offset; the model's hold may carry another."""
    brisbane = SLOT.astimezone(timezone_of(10))
    caller = [_service_tap(), _slot_tap(brisbane)]

    result, _, _ = await _run(caller, HOLD_CALL)

    assert _held(result)


def timezone_of(hours: int):  # noqa: ANN201 - a fixed-offset tz, local to these tests
    from datetime import timezone

    return timezone(timedelta(hours=hours))


async def test_a_note_the_voice_agent_added_is_not_the_callers_words() -> None:
    """A legacy delegated turn carries the agent's own paraphrase in brackets: that is not what
    the caller said, so it names nothing (`_delegated_message`)."""
    caller = [
        HumanMessage(
            content=(
                "book me something\n\n"
                f'[The voice agent passed this on as: "{MENS} at 3pm". Treat it as a hint.]'
            )
        )
    ]

    result, backend, _ = await _run(caller, HOLD_CALL)

    assert not _held(result) and backend._holds == {}


async def test_a_card_tap_is_never_read_as_words() -> None:
    """A tap sentence carries ids and ISO times; none of it is a time the caller said."""
    caller = [_tap("open", note="at 3pm Men's Haircut")]

    result, backend, _ = await _run(caller, HOLD_CALL)

    assert not _held(result) and backend._holds == {}


async def test_a_menu_of_one_service_needs_no_service_pick() -> None:
    menu = ToolMessage(
        content=json.dumps(
            [{"service": MENS, "duration_minutes": 45, "price": 65.0, "currency": "AUD"}]
        ),
        name="get_service_pricing",
        tool_call_id="call_menu",
    )
    caller = [HumanMessage(content="a booking at 3pm"), menu]

    result, _, _ = await _run(caller, HOLD_CALL)

    assert _held(result), "nothing to pick between: one service"


async def test_a_menu_of_two_services_still_needs_a_pick() -> None:
    menu = ToolMessage(
        content=json.dumps(
            [
                {"service": MENS, "duration_minutes": 45, "price": 65.0, "currency": "AUD"},
                {"service": BEARD, "duration_minutes": 60, "price": 90.0, "currency": "AUD"},
            ]
        ),
        name="get_service_pricing",
        tool_call_id="call_menu",
    )
    caller = [HumanMessage(content="a booking at 3pm"), menu]

    result, _, _ = await _run(caller, HOLD_CALL)

    assert not _held(result)


def _two_service_menu() -> ToolMessage:
    return ToolMessage(
        content=json.dumps(
            [
                {"service": MENS, "duration_minutes": 45, "price": 65.0, "currency": "AUD"},
                {"service": BEARD, "duration_minutes": 60, "price": 90.0, "currency": "AUD"},
            ]
        ),
        name="get_service_pricing",
        tool_call_id="call_menu",
    )


async def test_a_word_that_fits_two_services_is_not_a_pick_of_either() -> None:
    """ "A haircut" fits both: the model choosing the dearer one is the concierge picking."""
    caller = [HumanMessage(content="a haircut at 3pm"), _two_service_menu()]

    for service in (MENS, BEARD):
        result, backend, _ = await _run(caller, _hold(service=service))

        assert not _held(result) and backend._holds == {}, service
        assert "service" in _refusal(result)


async def test_a_service_said_in_full_is_a_pick_even_when_a_word_of_it_fits_another() -> None:
    caller = [HumanMessage(content="a haircut and beard trim at 3pm"), _two_service_menu()]

    result, _, _ = await _run(caller, _hold(service=BEARD))

    assert _held(result)


async def _seeded_booking(backend: StubBackend) -> str:
    start = SLOT + timedelta(days=3)
    backend._committed["seed:SQ_1"] = Booking(
        booking_ref="SQ_1",
        business_id="biz_salon_1",
        business_name="Sharp and Co. Barbers",
        location_id="loc_bne_valley",
        timezone="Australia/Brisbane",
        service=MENS,
        staff_name="Marcus",
        start_at=start,
        end_at=start + timedelta(minutes=45),
        status=BookingStatus.CONFIRMED,
    )
    return "SQ_1"


async def _reschedule(caller: list[Any], new_start: datetime) -> dict:
    backend = StubBackend(now=NOW)
    ref = await _seeded_booking(backend)
    tid = "u1:resched"
    handle = _handle_for(tid, "booking_ref", ref)
    call = {
        "name": "hold_reschedule_booking",
        "args": {"booking_ref": handle, "new_start_at": new_start.isoformat()},
        "id": "call_hold",
        "type": "tool_call",
    }
    listing = AIMessage(
        content="",
        tool_calls=[{"name": "my_bookings", "args": {}, "id": "call_l", "type": "tool_call"}],
    )
    model = ScriptedModel([listing, AIMessage(content="", tool_calls=[call])])
    graph = build_graph(
        backend, checkpointer=InMemorySaver(), model_factory=lambda tier, tools: model
    )
    return await graph.ainvoke(
        {"messages": caller, "pending_confirmation": None}, config=_config(tid)
    )


async def test_a_reschedule_to_a_time_the_caller_named_needs_no_service_pick() -> None:
    result = await _reschedule(
        [HumanMessage(content="move my booking to 4pm")],
        (SLOT + timedelta(days=4)).replace(hour=16),
    )

    assert _held(result), _refusal(result)


async def test_a_reschedule_to_a_time_nobody_named_is_refused() -> None:
    result = await _reschedule(
        [HumanMessage(content="move my booking")], (SLOT + timedelta(days=4)).replace(hour=16)
    )

    assert not _held(result)
    assert "time" in _refusal(result)


def test_a_cancel_is_not_a_pick_but_a_join_from_history_alone_is_refused() -> None:
    """A cancel chooses nothing the caller has not chosen. A waitlist join's venue or service
    must be the caller's (owner decision 2026-12-12, G-D32): with nothing named or accepted, it
    is refused, and the refusal asks to confirm it in one short question."""
    cancel = {"name": "hold_cancel_booking", "args": {"booking_ref": "h_x"}, "id": "c"}
    assert refusal_for_hold(cancel, []) is None

    join = {"name": "hold_join_waitlist", "args": {"business_id": "h_x", "service": "Beard Trim"}}
    text = refusal_for_hold({**join, "id": "c"}, []) or ""
    assert text.startswith("Not held: the ") and "ONE short question" in text
    assert "waitlist" in text
    named = [HumanMessage(content="Put me on the waitlist for a beard trim on Saturday")]
    assert refusal_for_hold({**join, "id": "c"}, named) is None, "the service named is theirs"


def test_a_hold_with_an_unreadable_time_is_left_to_the_tool_to_refuse() -> None:
    call = _hold(start_at="next Wednesday-ish")

    assert refusal_for_hold(call, [HumanMessage(content=MENS)]) is None


async def test_the_guard_can_be_turned_off_for_an_operator(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("CONCIERGE_REQUIRE_CALLER_PICK", "false")
    from concierge.config import get_settings

    get_settings.cache_clear()
    try:
        result, _, _ = await _run([], HOLD_CALL)
    finally:
        get_settings.cache_clear()

    assert _held(result)


async def test_a_refusal_logs_why_and_never_what_the_caller_said(
    caplog: pytest.LogCaptureFixture,
) -> None:
    caplog.set_level(logging.DEBUG)
    caller = [HumanMessage(content="my name is Wilhelmina Zothique, book me in")]

    await _run(caller, HOLD_CALL)

    lines = [r.getMessage() for r in caplog.records if "caller pick" in r.getMessage()]
    assert lines and all("unpicked=" in line for line in lines)
    assert all("Wilhelmina" not in r.getMessage() for r in caplog.records)
    assert all(MENS not in line for line in lines)


# --- the tap sentence and the time words: units ------------------------------------------------


def test_a_tap_sentence_reads_back_to_its_name_and_context() -> None:
    action = read_renderer_message(ordinary("hold_slot", slotId="h_s@2026-07-21T12:30:00+10:00"))
    words = action_words(action)

    assert words.startswith(TAP_WORDS_PREFIX)
    assert parse_action_words(words) == ("hold_slot", {"slotId": "h_s@2026-07-21T12:30:00+10:00"})


@pytest.mark.parametrize(
    "text",
    [
        "Hold 3pm with Mia",
        '[The voice agent passed this on as: "x"]',
        '[The caller tapped "x" on a card in the app. What it carried: {broken]',
        '[The caller tapped "x" on a card in the app. What it carried: [1, 2]]',
        "",
    ],
)
def test_words_that_are_not_a_whole_tap_sentence_read_as_none(text: str) -> None:
    assert parse_action_words(text) is None


def test_a_tap_sentence_cut_at_the_length_cap_reads_as_none() -> None:
    action = read_renderer_message(ordinary("x", blob="y" * 5000))

    assert parse_action_words(action_words(action)) is None


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("12:30", {(12, 30), (0, 30)}),
        ("at 12:30 please", {(12, 30), (0, 30)}),
        ("17:45", {(17, 45)}),
        ("9.30am", {(9, 30)}),
        ("3pm", {(15, 0)}),
        ("3 PM", {(15, 0)}),
        ("12pm", {(12, 0)}),
        ("12am", {(0, 0)}),
        ("at three", {(3, 0), (15, 0)}),
        ("around 3", {(3, 0), (15, 0)}),
        ("at twelve", {(12, 0), (0, 0)}),
        ("noon", {(12, 0)}),
        ("midday", {(12, 0)}),
        ("three o'clock", {(3, 0), (15, 0)}),
        ("half past two", {(2, 30), (14, 30)}),
        ("half two", {(2, 30), (14, 30)}),
        ("quarter past four", {(4, 15), (16, 15)}),
        ("quarter to five", {(4, 45), (16, 45)}),
        ("twelve thirty", {(12, 30), (0, 30)}),
        ("ten forty-five", {(10, 45), (22, 45)}),
        ("nine thirty in the morning", {(9, 30), (21, 30)}),
        ("nine in the morning", {(9, 0)}),
        ("four in the afternoon", {(16, 0)}),
        ("seven in the evening", {(19, 0)}),
        ("the 9 in the morning", {(9, 0)}),
    ],
)
def test_the_clock_times_a_caller_can_say(text: str, expected: set[tuple[int, int]]) -> None:
    assert spoken_clock_times(text) >= expected


@pytest.mark.parametrize(
    "text",
    [
        "book me a haircut",
        "in the afternoon",
        "sometime next week",
        "I have 3 kids",
        "the 21st",
        "",
    ],
)
def test_words_that_name_no_clock_time_name_none(text: str) -> None:
    assert spoken_clock_times(text) == set()


def test_half_past_nine_in_the_morning_is_not_nine_oclock() -> None:
    assert (9, 0) not in spoken_clock_times("half past nine in the morning")
    assert (9, 0) not in spoken_clock_times("quarter to nine in the morning")


def test_a_service_is_named_by_a_whole_word_of_its_name() -> None:
    menu = [MENS, BEARD, "Buzz Cut", "Pet Grooming"]

    assert named_services("a haircut please", menu) == {MENS, BEARD}
    assert named_services("the buzz cut", menu) == {"Buzz Cut"}
    assert named_services("grooming for my dog", menu) == {"Pet Grooming"}
    assert named_services("book me in", menu) == set()
    assert named_services("anything free", menu) == set()
    assert named_services("hair", menu) == set(), "part of a word is not the word"


# --- TC-021 / FR-030: the option card is attached by code --------------------------------------


def _menu_events(venue_services: str = "biz_salon_1", caps: Any = CAPS) -> list[tuple[str, Any]]:
    session = f"s-menu-{venue_services}"
    tid = thread_id("u1", session)
    handle = _handle_for(tid, "business_id", venue_services)
    pricing = {
        "name": "get_service_pricing",
        "args": {"business_id": handle},
        "id": "call_menu",
        "type": "tool_call",
    }
    client, _ = _client(
        [
            AIMessage(content="", tool_calls=[SEARCH]),
            AIMessage(content="", tool_calls=[pricing]),
            AIMessage(content="Which one would you like?"),
        ]
    )
    body: dict[str, Any] = {"session_id": session, "message": "book me a haircut"}
    if caps is not None:
        body["a2ui_capabilities"] = caps
    return _events(client, body, **LOCATED)


def test_tc021_a_menu_of_several_services_is_sent_as_a_card_of_taps() -> None:
    events = _menu_events("biz_salon_1")

    cards = [c for a in _actions(events) for c in components(a)]
    buttons = [c for c in cards if c["component"] == "Button"]
    picks = [b["action"]["event"] for b in buttons]
    assert [p["name"] for p in picks] == [PICK_SERVICE_ACTION_NAME] * 2
    assert {p["context"]["service"] for p in picks} == {MENS, BEARD}
    for pick in picks:
        # The venue is the conversation's handle, never a real id (the model's tools take it).
        assert pick["context"]["business_id"].startswith("h_")
    assert card_kinds(_actions(events)).count("Card") == 1


def test_tc021_a_menu_of_one_service_sends_no_card() -> None:
    events = _menu_events("biz_salon_3")

    kinds = card_kinds(_actions(events))
    assert "Card" not in kinds
    assert [k for k in kinds if k != "VenueList"] == []


def test_tc021_an_app_that_cannot_draw_the_catalog_gets_no_menu_card() -> None:
    assert _actions(_menu_events("biz_salon_1", caps=None)) == []


def test_the_service_menu_builder_shows_each_service_with_its_price() -> None:
    services = [
        {"service": "Skin Fade", "duration_minutes": 30, "price": 35.0, "currency": "AUD"},
        {
            "service": "Beard",
            "duration_minutes": 15,
            "price": 20.0,
            "currency": "AUD",
            "price_type": "from",
        },
        {
            "service": "Wash",
            "duration_minutes": 10,
            "price": 0.0,
            "currency": "AUD",
            "price_type": "free",
        },
    ]

    built = service_menu(services, "Sharp and Co.", "h_biz", new_id=lambda kind: f"{kind}-1")

    assert built is not None
    from concierge.agent_ui.catalog import check

    check(built)
    text = json.dumps(built)
    assert "Skin Fade" in text and "35" in text and "from" in text and "free" in text
    assert "Sharp and Co." in text


def test_the_service_menu_builder_has_nothing_to_offer_with_fewer_than_two() -> None:
    one = [{"service": "Skin Fade", "duration_minutes": 30, "price": 35.0, "currency": "AUD"}]

    assert service_menu(one, "Sharp", "h_biz") is None
    assert service_menu([], "Sharp", "h_biz") is None
    assert service_menu("Not taking bookings", "Sharp", "h_biz") is None


# --- the whole flow over /v1/chat: options, taps, hold -----------------------------------------


def test_tc021_tc023_the_caller_picks_a_service_then_a_time_and_the_hold_is_exactly_that() -> None:
    session = "s-flow"
    tid = thread_id("u1", session)
    business = _handle_for(tid, "business_id", "biz_salon_1")
    location = _handle_for(tid, "location_id", "loc_bne_valley")
    pricing = {
        "name": "get_service_pricing",
        "args": {"business_id": business},
        "id": "call_menu",
        "type": "tool_call",
    }
    availability = {
        "name": "get_availability",
        "args": {
            "business_id": business,
            "location_id": location,
            "service": BEARD,
            "date_from": "2026-07-21",
            "date_to": "2026-07-22",
        },
        "id": "call_slots",
        "type": "tool_call",
    }
    # Replies in order: search, pricing, words | availability, words | hold.
    model = StreamingScriptedModel(
        replies=[
            AIMessage(content="", tool_calls=[SEARCH]),
            AIMessage(content="", tool_calls=[pricing]),
            AIMessage(content="Which service?"),
            AIMessage(content="", tool_calls=[availability]),
            AIMessage(content="Which time?"),
        ]
    )
    backend = StubBackend(now=NOW)
    graph = build_graph(backend, checkpointer=InMemorySaver(), model_factory=lambda t, x: model)
    client = TestClient(create_app(graph=graph, backend=backend))

    first = _events(
        client,
        {"session_id": session, "message": "book me a haircut", "a2ui_capabilities": CAPS},
        **LOCATED,
    )
    menu = [c for a in _actions(first) for c in components(a) if c["component"] == "Button"]
    pick = next(
        b["action"]["event"] for b in menu if b["action"]["event"]["context"]["service"] == BEARD
    )

    tap = ordinary(pick["name"], **pick["context"])
    second = _events(
        client, {"session_id": session, "a2ui_action": tap, "a2ui_capabilities": CAPS}, **LOCATED
    )
    pickers = [c for a in _actions(second) for c in components(a) if c["component"] == "SlotPicker"]
    assert pickers, card_kinds(_actions(second))
    slot = pickers[0]["slots"][0]
    hold_event = pickers[0]["holdAction"]["event"]
    start = slot["startAt"]

    # The model proposes exactly what was picked: that service, that time, that professional.
    model.replies.append(
        AIMessage(
            content="",
            tool_calls=[
                {
                    "name": "hold_create_booking",
                    "args": {
                        "business_id": business,
                        "location_id": location,
                        "service": BEARD,
                        "staff_name": "Marcus",
                        "staff_id": hold_event["context"]["staff_id"],
                        "start_at": start,
                    },
                    "id": "call_hold",
                    "type": "tool_call",
                }
            ],
        )
    )
    slot_tap = ordinary("hold_slot", **hold_event["context"], slotId=slot["id"])
    third = _events(
        client,
        {"session_id": session, "a2ui_action": slot_tap, "a2ui_capabilities": CAPS},
        **LOCATED,
    )

    assert any(name == "confirm" for name, _ in third), [n for n, _ in third]
    assert len(backend._holds) == 1
    ((_, hold),) = backend._holds.values()
    assert hold.service == BEARD
    assert hold.start_at.isoformat() == datetime.fromisoformat(start).isoformat()


# --- TC-047 / EC-008: nothing free, show what is, do not pick ---------------------------------


def test_tc047_nothing_free_in_the_named_window_shows_what_is_free_and_picks_nothing() -> None:
    session = "s-empty"
    tid = thread_id("u1", session)
    business = _handle_for(tid, "business_id", "biz_salon_1")
    location = _handle_for(tid, "location_id", "loc_bne_valley")

    def availability(call_id: str, **extra: Any) -> dict:
        return {
            "name": "get_availability",
            "args": {
                "business_id": business,
                "location_id": location,
                "service": MENS,
                "date_from": "2026-07-21",
                "date_to": "2026-07-22",
                **extra,
            },
            "id": call_id,
            "type": "tool_call",
        }

    client, backend = _client(
        [
            AIMessage(content="", tool_calls=[SEARCH]),
            # The caller named 3am: nothing is free then, so the window answers "outside it".
            AIMessage(
                content="",
                tool_calls=[availability("call_window", from_time="03:00", to_time="04:00")],
            ),
            AIMessage(content="", tool_calls=[availability("call_wide")]),
            # The model tries to pick one itself.
            AIMessage(content="", tool_calls=[_hold(start_at=SLOT_TEXT)]),
            AIMessage(content="Nothing at 3am. Here is what is free."),
        ]
    )
    body = {"session_id": session, "message": f"a {MENS} at 3am", "a2ui_capabilities": CAPS}

    events = _events(client, body, **LOCATED)

    kinds = card_kinds(_actions(events))
    assert "SlotPicker" in kinds, "the card of what is free"
    assert not any(name == "confirm" for name, _ in events), "no hold: the concierge did not pick"
    assert backend._holds == {}


# --- FR-031 / TC-022 / FR-030: the prompt names what the code enforces ------------------------


# 2026-12-12 streamline: `nothing-free-then-show-what-is-and-do-not-pick` was merged into
# `offer-a-concrete-alternative-when-unavailable`, and the voice `options-are-on-the-screen-...`
# into the shared options rule and `voice_register.deliver-shortlist-as-one-turn`.
RULE_IDS = (
    "proposing.the-caller-picks-never-you",
    "discovery.more-than-one-fit-means-show-the-options",
    "proposing.offer-a-concrete-alternative-when-unavailable",
    "voice_register.deliver-shortlist-as-one-turn",
)


@pytest.mark.parametrize("rule_id", RULE_IDS)
def test_the_prompt_carries_the_pick_rules(rule_id: str) -> None:
    assert rule_by_id(rule_id).text


def test_tc022_the_proposing_rule_forbids_naming_a_time_nobody_named() -> None:
    text = rule_by_id("proposing.the-caller-picks-never-you").text

    assert "never name a specific time" in text
    assert "named or picked" in text
    assert "refused" in text


def test_the_options_rule_says_the_card_is_sent_for_you() -> None:
    text = rule_by_id("discovery.more-than-one-fit-means-show-the-options").text

    assert "card" in text and "`get_service_pricing`" in text and "`get_availability`" in text


def test_the_empty_window_rule_shows_what_is_free() -> None:
    text = rule_by_id("proposing.offer-a-concrete-alternative-when-unavailable").text

    assert "has nothing at the time asked" in text
    assert "The caller picks; never hold one for them" in text


def test_the_voice_rule_keeps_a_spoken_list_short() -> None:
    rule = rule_by_id("voice_register.deliver-shortlist-as-one-turn")

    assert rule.modality == "voice"
    assert "at most three options in one breath" in rule.text
    assert "The rest are on their screen" in rule.text


def test_the_pick_rules_are_in_the_rendered_prompts() -> None:
    from concierge.brain.prompts import CONCIERGE_SYSTEM_PROMPT, CONCIERGE_VOICE_SYSTEM_PROMPT

    shared = rule_by_id("proposing.the-caller-picks-never-you").text
    voice = rule_by_id("voice_register.deliver-shortlist-as-one-turn").text
    assert shared in CONCIERGE_SYSTEM_PROMPT and shared in CONCIERGE_VOICE_SYSTEM_PROMPT
    assert voice not in CONCIERGE_SYSTEM_PROMPT and voice in CONCIERGE_VOICE_SYSTEM_PROMPT
    assert len({r.id for r in RULES}) == len(RULES)


def test_now_is_the_time_the_tests_run_at() -> None:
    assert NOW == datetime(2026, 7, 17, 12, 0, tzinfo=UTC)


# --- FR-031 in code: a reply cannot name a service or time the caller has not picked ----------
#
# The hold guard above refuses a HOLD nobody picked. These cover the other half of FR-031: the
# words. A final reply that proposes one service or one time out of several never reaches the
# caller; the options go out instead (the card, and a short line listing them as choices).

WEDNESDAY = datetime(2026, 7, 22, 9, 0, tzinfo=timezone(timedelta(hours=10)))
SLOT_CALL = {
    "name": "get_availability",
    "args": {"business_id": "h_biz", "service": MENS},
    "id": "call_slots",
    "type": "tool_call",
}
MENU_CALL = {
    "name": "get_service_pricing",
    "args": {"business_id": "h_biz"},
    "id": "call_menu",
    "type": "tool_call",
}


def _slots_result(*hours: int) -> ToolMessage:
    """A ``get_availability`` result of one Wednesday with a free slot at each hour given."""
    from concierge.tools.backend import _spoken_time

    slots = []
    for hour in hours:
        start = WEDNESDAY.replace(hour=hour)
        slots.append(
            {
                "start_at": start.isoformat(),
                "end_at": (start + timedelta(minutes=45)).isoformat(),
                "staff_id": "h_staff",
                "staff_name": "a stylist",
                "when": _spoken_time(start),
            }
        )
    body = {
        "timezone": "Australia/Brisbane",
        "location_id": "h_loc",
        "days": [{"day": "Wednesday 2026-07-22", "slots": slots}],
    }
    return ToolMessage(content=json.dumps(body), name="get_availability", tool_call_id="call_slots")


def _menu_result(*services: str) -> ToolMessage:
    rows = [
        {"service": s, "duration_minutes": 45, "price": 65.0, "currency": "AUD"} for s in services
    ]
    return ToolMessage(
        content=json.dumps(rows), name="get_service_pricing", tool_call_id="call_menu"
    )


def _asked(call: dict, *results: ToolMessage) -> list[Any]:
    """The tool call the model made and what came back, as the thread holds them."""
    return [AIMessage(content="", tool_calls=[call]), *results]


async def _answer(
    thread: list[Any], reply: str, modality: str | None = None
) -> tuple[AIMessage, ScriptedModel]:
    """One turn over ``thread`` (the caller's words and the tool results so far): the model's
    next, final reply is ``reply``. Returns the reply the thread ended on, and the model."""
    model = ScriptedModel([AIMessage(content=reply)])
    graph = build_graph(
        StubBackend(now=NOW), checkpointer=InMemorySaver(), model_factory=lambda t, x: model
    )
    config = _config("u1:reply")
    if modality is not None:
        config["configurable"]["modality"] = modality
    result = await graph.ainvoke({"messages": thread, "pending_confirmation": None}, config=config)
    final = result["messages"][-1]
    assert isinstance(final, AIMessage)
    return final, model


def _three_times(*caller: Any) -> list[Any]:
    return [*caller, *_asked(SLOT_CALL, _slots_result(9, 11, 14))]


async def test_a_reply_that_proposes_a_time_nobody_picked_sends_the_times_instead() -> None:
    """The dev call of 2026-11-30: the concierge listed times, then proposed Wed 09:30 itself."""
    thread = _three_times(HumanMessage(content=f"I want a {MENS} on Wednesday"))

    final, model = await _answer(thread, "Great, I'll book you in on Wednesday at nine.")

    assert "I'll book" not in str(final.content)
    for said in ("nine", "eleven", "two"):
        assert said in str(final.content), "the times go out as choices"
    assert str(final.content).rstrip().endswith("?")
    assert model.calls == 1, "the fixed line costs no second model call"


async def test_a_time_proposal_is_replaced_the_same_in_voice() -> None:
    thread = _three_times(HumanMessage(content=f"I want a {MENS} on Wednesday"))

    final, _ = await _answer(thread, "How about Wednesday at nine?", modality="voice")

    assert "How about" not in str(final.content) and "eleven" in str(final.content)


@pytest.mark.parametrize(
    "reply",
    [
        "How about 9:00 AM on Wednesday?",
        "How about nine on Wednesday?",
        "How about nine in the morning?",
        "I'll book you in for 9am.",
    ],
)
async def test_every_way_of_naming_the_one_time_is_a_proposal(reply: str) -> None:
    thread = _three_times(HumanMessage(content=f"I want a {MENS} on Wednesday"))

    final, _ = await _answer(thread, reply)

    assert str(final.content).startswith("Which time suits you")


async def test_a_list_of_times_offered_as_a_choice_passes_untouched() -> None:
    thread = _three_times(HumanMessage(content=f"I want a {MENS} on Wednesday"))
    replies = [
        "We have 9:00 AM, 11:00 AM or 2:00 PM on Wednesday. Which suits you?",
        "We have Wednesday at nine, at eleven or at two. Which suits you?",
    ]

    for reply in replies:
        final, model = await _answer(thread, reply)
        assert final.content == reply and model.calls == 1


async def test_a_time_the_caller_named_passes_untouched() -> None:
    thread = _three_times(HumanMessage(content=f"a {MENS} on Wednesday at 9am please"))
    reply = "Nine on Wednesday is free. Shall I hold it?"

    final, _ = await _answer(thread, reply)

    assert final.content == reply


async def test_a_time_the_caller_tapped_passes_untouched() -> None:
    thread = _three_times(HumanMessage(content=f"a {MENS} on Wednesday"), _slot_tap(WEDNESDAY))
    reply = "Wednesday at nine, got it."

    final, _ = await _answer(thread, reply)

    assert final.content == reply


async def test_one_free_time_is_no_choice_so_the_reply_passes() -> None:
    thread = [
        HumanMessage(content=f"a {MENS} on Wednesday"),
        *_asked(SLOT_CALL, _slots_result(9)),
    ]
    reply = "Only 9:00 AM is free on Wednesday. Shall I hold it?"

    final, _ = await _answer(thread, reply)

    assert final.content == reply


async def test_a_time_that_is_not_one_of_the_free_times_is_not_a_proposal() -> None:
    thread = _three_times(HumanMessage(content=f"a {MENS} on Wednesday"))
    reply = "The salon opens at eight and closes at six. Which time suits you?"

    final, _ = await _answer(thread, reply)

    assert final.content == reply, "eight and six are not free times"


async def test_a_service_proposed_out_of_several_sends_the_menu_instead() -> None:
    thread = [
        HumanMessage(content="book me a haircut"),
        *_asked(MENU_CALL, _menu_result(MENS, BEARD)),
    ]

    final, model = await _answer(thread, f"Sure, I'll book you the {MENS}.")

    assert "I'll book" not in str(final.content)
    assert MENS in str(final.content) and BEARD in str(final.content)
    assert str(final.content).rstrip().endswith("?")
    assert model.calls == 1


async def test_services_offered_as_a_choice_pass_untouched() -> None:
    thread = [
        HumanMessage(content="book me a haircut"),
        *_asked(MENU_CALL, _menu_result(MENS, BEARD)),
    ]
    reply = f"We have the {MENS} or the {BEARD}. Which would you like?"

    final, _ = await _answer(thread, reply)

    assert final.content == reply


async def test_a_service_the_caller_tapped_or_named_in_full_passes_untouched() -> None:
    menu = _asked(MENU_CALL, _menu_result(MENS, BEARD))
    tapped = [HumanMessage(content="book me a haircut"), *menu, _service_tap(MENS)]
    said = [HumanMessage(content=f"book me a {BEARD}"), *menu]

    for thread, service in ((tapped, MENS), (said, BEARD)):
        reply = f"The {service} it is. What day suits you?"
        final, _ = await _answer(thread, reply)
        assert final.content == reply


async def test_a_menu_of_one_service_is_no_choice_so_the_reply_passes() -> None:
    thread = [HumanMessage(content="book me in"), *_asked(MENU_CALL, _menu_result(MENS))]
    reply = f"All we do is the {MENS}. What day suits you?"

    final, _ = await _answer(thread, reply)

    assert final.content == reply


async def test_the_service_is_settled_before_the_time() -> None:
    thread = [
        HumanMessage(content="book me a haircut on Wednesday"),
        *_asked(MENU_CALL, _menu_result(MENS, BEARD)),
        *_asked(SLOT_CALL, _slots_result(9, 11, 14)),
    ]

    final, _ = await _answer(thread, f"I'll book the {MENS} on Wednesday at nine.")

    assert MENS in str(final.content) and BEARD in str(final.content)
    assert "eleven" not in str(final.content), "one question at a time: the service first"


async def test_a_readback_of_a_hold_the_caller_picked_is_not_touched() -> None:
    """After a commit the reply names the service and time of a hold that already passed the
    guard; it is a read-back, not a proposal."""
    done = ToolMessage(
        content="Booked and confirmed: Men's Haircut on Wednesday at nine in the morning.",
        name="confirm_hold",
        tool_call_id="call_hold",
    )
    thread = [
        HumanMessage(content="book me a haircut"),
        *_asked(MENU_CALL, _menu_result(MENS, BEARD)),
        *_asked(SLOT_CALL, _slots_result(9, 11, 14)),
        AIMessage(content="", tool_calls=[HOLD_CALL]),
        done,
    ]
    reply = f"You're booked: the {MENS} on Wednesday at nine."

    final, _ = await _answer(thread, reply)

    assert final.content == reply


async def test_an_operator_can_turn_the_reply_check_off_with_the_hold_guard(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("CONCIERGE_REQUIRE_CALLER_PICK", "false")
    from concierge.config import get_settings

    get_settings.cache_clear()
    try:
        thread = _three_times(HumanMessage(content=f"I want a {MENS} on Wednesday"))
        reply = "I'll book you in on Wednesday at nine."
        final, _ = await _answer(thread, reply)
    finally:
        get_settings.cache_clear()

    assert final.content == reply


async def test_a_replaced_reply_is_logged_by_kind_and_never_by_value(
    caplog: pytest.LogCaptureFixture,
) -> None:
    caplog.set_level(logging.DEBUG)
    thread = _three_times(HumanMessage(content=f"I want a {MENS} on Wednesday"))

    await _answer(thread, "I'll book you in on Wednesday at nine.")

    lines = [r.getMessage() for r in caplog.records if "reply replaced" in r.getMessage()]
    assert lines and all("kind=time" in line for line in lines)
    assert all("nine" not in line and MENS not in line for line in lines)


def _words_of(events: list[tuple[str, Any]]) -> str:
    return "".join(data["text"] for name, data in events if name == "token")


def test_a_time_proposal_over_chat_reaches_the_app_as_the_slot_card_and_a_question() -> None:
    session = "s-reply-time"
    tid = thread_id("u1", session)
    business = _handle_for(tid, "business_id", "biz_salon_1")
    location = _handle_for(tid, "location_id", "loc_bne_valley")
    availability = {
        "name": "get_availability",
        "args": {
            "business_id": business,
            "location_id": location,
            "service": MENS,
            "date_from": "2026-07-21",
            "date_to": "2026-07-22",
        },
        "id": "call_slots",
        "type": "tool_call",
    }
    client, _ = _client(
        [
            AIMessage(content="", tool_calls=[SEARCH]),
            AIMessage(content="", tool_calls=[availability]),
            AIMessage(content="Lovely, I'll book you in on Tuesday at nine."),
        ]
    )
    body = {
        "session_id": session,
        "message": f"a {MENS} on Tuesday",
        "a2ui_capabilities": CAPS,
    }

    events = _events(client, body, **LOCATED)

    spoken = _words_of(events)
    assert "I'll book" not in spoken, "the proposal never reached the caller"
    assert spoken.rstrip().endswith("?") and "ten" in spoken
    assert card_kinds(_actions(events)).count("SlotPicker") >= 1


def test_a_service_proposal_over_chat_reaches_the_app_as_the_menu_card_and_a_question() -> None:
    session = "s-reply-menu"
    tid = thread_id("u1", session)
    business = _handle_for(tid, "business_id", "biz_salon_1")
    pricing = {
        "name": "get_service_pricing",
        "args": {"business_id": business},
        "id": "call_menu",
        "type": "tool_call",
    }
    client, _ = _client(
        [
            AIMessage(content="", tool_calls=[SEARCH]),
            AIMessage(content="", tool_calls=[pricing]),
            AIMessage(content=f"Perfect, the {MENS} for you."),
        ]
    )
    body = {"session_id": session, "message": "book me a haircut", "a2ui_capabilities": CAPS}

    events = _events(client, body, **LOCATED)

    spoken = _words_of(events)
    assert "Perfect" not in spoken
    assert MENS in spoken and BEARD in spoken and spoken.rstrip().endswith("?")
    buttons = [c for a in _actions(events) for c in components(a) if c["component"] == "Button"]
    assert len(buttons) == 2, "the menu card went out"


def test_an_app_without_cards_gets_the_question_and_no_card() -> None:
    session = "s-reply-nocards"
    tid = thread_id("u1", session)
    business = _handle_for(tid, "business_id", "biz_salon_1")
    pricing = {
        "name": "get_service_pricing",
        "args": {"business_id": business},
        "id": "call_menu",
        "type": "tool_call",
    }
    client, _ = _client(
        [
            AIMessage(content="", tool_calls=[SEARCH]),
            AIMessage(content="", tool_calls=[pricing]),
            AIMessage(content=f"Perfect, the {MENS} for you."),
        ]
    )

    events = _events(client, {"session_id": session, "message": "book me a haircut"}, **LOCATED)

    assert "Perfect" not in _words_of(events) and MENS in _words_of(events)
    assert _actions(events) == []


def test_options_shown_in_an_earlier_turn_are_sent_again_with_the_line() -> None:
    session = "s-reply-again"
    tid = thread_id("u1", session)
    business = _handle_for(tid, "business_id", "biz_salon_1")
    pricing = {
        "name": "get_service_pricing",
        "args": {"business_id": business},
        "id": "call_menu",
        "type": "tool_call",
    }
    client, _ = _client(
        [
            AIMessage(content="", tool_calls=[SEARCH]),
            AIMessage(content="", tool_calls=[pricing]),
            AIMessage(content="Which service?"),
            AIMessage(content=f"Then the {MENS} it is."),
        ]
    )
    first = _events(
        client,
        {"session_id": session, "message": "book me a haircut", "a2ui_capabilities": CAPS},
        **LOCATED,
    )
    assert card_kinds(_actions(first)).count("Card") == 1

    second = _events(
        client,
        {"session_id": session, "message": "whichever", "a2ui_capabilities": CAPS},
        **LOCATED,
    )

    assert "Then the" not in _words_of(second) and MENS in _words_of(second)
    buttons = [c for a in _actions(second) for c in components(a) if c["component"] == "Button"]
    assert len(buttons) == 2, "the menu is drawn again beside the line, as a new card"
