"""A calendar clash found at hold time is warned of first, with other times (golden round 5, fix
list FX-06; owner decision 2026-12-12 on CL-01 and CL-07).

CL-01 round 5: the caller named everything ("a men's haircut at QuickClips Express this Monday at
3pm"), the agent held at once, and the only mention of the dentist was the readback's 'Overlaps
"Dentist" at three. Shall I book …?': no other time could be offered. The owner's reference:
"That overlaps your dentist at 3 on Monday. Still book 3, or QuickClips has 1 or 4:30?".

Now a hold that meets a calendar event the caller has not heard about is released before any
readback: the model is told the clash with its time and up to two other free times that clash
with nothing, to say in one reply. The clashing time is held only once the caller, having heard it,
still picks it; that readback leaves the clash out (said once) and no second card goes out. The
clash card goes out with the warning. Always-confirm is untouched: a commit still needs the
readback and a yes.
"""

from __future__ import annotations

from datetime import UTC, datetime, timedelta
from typing import Any
from zoneinfo import ZoneInfo

from langchain_core.messages import AIMessage, HumanMessage, ToolMessage
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.types import Command

from concierge.brain import clashes
from concierge.brain.graph import build_graph
from concierge.tools.backend import StubBackend
from concierge.tools.capabilities import CLASH_NOT_HELD_PREFIX
from concierge.tools.contracts import BookingStatus, DataConsentKind, HoldAction
from concierge.tools.principal import PRINCIPAL_CONFIG_KEY, Principal
from tests.unit._caller_picked import caller_picked
from tests.unit.test_conflict_check_calendar_events import ReadingModel, _call

BRISBANE = ZoneInfo("Australia/Brisbane")
NOW = datetime(2026, 7, 17, 0, 0, tzinfo=UTC)  # Friday 10:00 in Brisbane
MONDAY_3PM = datetime(2026, 7, 20, 15, 0, tzinfo=BRISBANE)
MONDAY_4PM = datetime(2026, 7, 20, 16, 0, tzinfo=BRISBANE)
USER = Principal(user_id="u1")

HOLD = {
    "business_id": "biz_salon_1",
    "service": "Men's Haircut",
    "start_at": MONDAY_3PM.isoformat(),
    "location_id": "loc_bne_valley",
}
HOLD_CALL = {"name": "hold_create_booking", "args": HOLD}
READBACK = (
    "Shall I book a Men's Haircut with Marcus at Sharp and Co. Barbers on Monday the twentieth "
    "at three, sixty-five Australian dollars?"
)
WARNING = "That overlaps your Dentist at three. Still book three, or two or four?"


def _dentist_world() -> StubBackend:
    backend = StubBackend(now=NOW)
    backend.set_data_consent(DataConsentKind.CALENDAR, True)
    backend.seed_calendar_item(
        title="Dentist", start_at=MONDAY_3PM, end_at=MONDAY_3PM + timedelta(hours=1)
    )
    return backend


def _config(thread: str) -> dict[str, Any]:
    return {"configurable": {PRINCIPAL_CONFIG_KEY: USER, "thread_id": thread}}


def _hold(call_id: str, start: datetime = MONDAY_3PM) -> AIMessage:
    return _call("hold_create_booking", call_id, **{**HOLD, "start_at": start.isoformat()})


def _answer(messages: list[Any], call_id: str) -> ToolMessage:
    return next(m for m in messages if isinstance(m, ToolMessage) and m.tool_call_id == call_id)


async def _first_turn(backend: StubBackend, model: ReadingModel, thread: str) -> tuple[Any, Any]:
    graph = build_graph(backend, checkpointer=InMemorySaver(), model_factory=lambda t, x: model)
    config = _config(thread)
    first = await graph.ainvoke(
        {
            "messages": [
                *caller_picked(HOLD_CALL),
                HumanMessage(content="Book a men's haircut at Sharp & Co this Monday at 3pm"),
            ],
            "pending_confirmation": None,
        },
        config=config,
    )
    return graph, first


async def test_cl01_a_clash_not_yet_heard_is_not_held_and_other_times_are_offered() -> None:
    backend = _dentist_world()
    model = ReadingModel([_hold("call_hold"), AIMessage(content=WARNING)])
    _graph, first = await _first_turn(backend, model, "u1:cl01")

    assert "__interrupt__" not in first, "no readback over a clash the caller has not heard"
    assert first["messages"][-1].content == WARNING
    answer = _answer(first["messages"], "call_hold")
    text = str(answer.content)
    assert text.startswith(CLASH_NOT_HELD_PREFIX)
    assert '"Dentist" at three' in text
    # The nearest two free times that day that clash with nothing, each with its start_at.
    assert "two (start_at 2026-07-20T14:00:00+10:00)" in text
    assert "four (start_at 2026-07-20T16:00:00+10:00)" in text
    assert "Still book three, or two or four?" in text
    # Nothing is left held and nothing is booked.
    assert await backend.my_bookings(USER) == []
    assert backend._holds == {}, "the proposal was released"
    # The clash card goes out with the warning, and the warning is recorded as said and shown.
    (card,) = answer.artifact["clashes"]
    assert card["title"] == "Dentist" and card["kind"] == "calendar_event"
    record = answer.response_metadata[clashes.CLASH_RECORD_KEY]
    assert len(record["spoken"]) == len(record["shown"]) == 1
    assert answer.response_metadata[clashes.FREE_INSTEAD_KEY] == [
        "2026-07-20T14:00:00+10:00",
        "2026-07-20T16:00:00+10:00",
    ]
    assert len(model.seen) == 2, "the hold, then the reply that warns"


async def test_cl01_still_book_three_holds_it_with_no_clash_in_the_readback() -> None:
    backend = _dentist_world()
    model = ReadingModel(
        [
            _hold("call_hold_1"),
            AIMessage(content=WARNING),
            _hold("call_hold_2"),
            AIMessage(content="Booked."),
        ]
    )
    graph, _ = await _first_turn(backend, model, "u1:cl01-anyway")
    config = _config("u1:cl01-anyway")

    second = await graph.ainvoke({"messages": [HumanMessage(content="Book 3 anyway.")]}, config)
    readback = second["__interrupt__"][0].value
    assert readback["summary"] == READBACK, "the clash was said once, in the warning"
    assert "clash_cards" not in readback, "the card is already on screen"

    await graph.ainvoke(Command(resume="Yes."), config=config)
    (booking,) = await backend.my_bookings(USER)
    assert booking.status is BookingStatus.CONFIRMED
    assert booking.start_at == MONDAY_3PM
    # hold (released), warning, hold again, the reply after the commit: no replayed model call.
    assert len(model.seen) == 4


async def test_cl07_four_then_holds_the_other_time_with_a_plain_readback() -> None:
    backend = _dentist_world()
    model = ReadingModel(
        [
            _hold("call_hold_1"),
            AIMessage(content=WARNING),
            _hold("call_hold_2", MONDAY_4PM),
            AIMessage(content="Booked."),
        ]
    )
    graph, _ = await _first_turn(backend, model, "u1:cl07")
    config = _config("u1:cl07")

    second = await graph.ainvoke({"messages": [HumanMessage(content="4pm then.")]}, config)
    readback = second["__interrupt__"][0].value
    assert "Overlaps" not in readback["summary"]
    assert "at four" in readback["summary"]
    await graph.ainvoke(Command(resume={"confirmed": True}), config=config)
    (booking,) = await backend.my_bookings(USER)
    assert booking.start_at == MONDAY_4PM
    assert len(model.seen) == 4


async def test_a_second_hold_in_the_same_turn_is_not_held_either() -> None:
    """The caller has not answered the warning yet: a hold again in the same turn is still
    released, so no readback ever asks to book over a clash the caller has not heard."""
    backend = _dentist_world()
    model = ReadingModel([_hold("call_hold_1"), _hold("call_hold_2"), AIMessage(content=WARNING)])
    _graph, first = await _first_turn(backend, model, "u1:same-turn")

    assert "__interrupt__" not in first
    assert str(_answer(first["messages"], "call_hold_2").content).startswith(CLASH_NOT_HELD_PREFIX)
    assert len(model.seen) == 3


async def test_no_other_free_time_says_so() -> None:
    backend = _dentist_world()
    # The whole afternoon taken by the event: nothing else that day is free of it.
    backend.seed_calendar_item(
        title="Dentist",
        start_at=datetime(2026, 7, 20, 8, 0, tzinfo=BRISBANE),
        end_at=datetime(2026, 7, 20, 20, 0, tzinfo=BRISBANE),
    )
    model = ReadingModel([_hold("call_hold"), AIMessage(content="That overlaps your dentist.")])
    _graph, first = await _first_turn(backend, model, "u1:none-free")
    text = str(_answer(first["messages"], "call_hold").content)
    assert text.startswith(CLASH_NOT_HELD_PREFIX)
    assert "No other time that day is free of it" in text


async def test_clash_ok_without_prior_warning_is_ignored_and_not_held() -> None:
    """Guard: ``clash_ok=True`` before the caller has heard the clash is treated as unset — the
    hold is released and the FX-06 not-held answer is returned."""
    backend = _dentist_world()
    call = _call("hold_create_booking", "call_hold", **{**HOLD, "clash_ok": True})
    model = ReadingModel([call, AIMessage(content=WARNING)])
    _graph, first = await _first_turn(backend, model, "u1:clash-ok-unwarned")

    assert "__interrupt__" not in first, "never hold an unheard clash even with clash_ok=True"
    assert str(_answer(first["messages"], "call_hold").content).startswith(CLASH_NOT_HELD_PREFIX)
    assert backend._holds == {}
    assert await backend.my_bookings(USER) == []
    assert len(model.seen) == 2


async def test_clash_ok_in_same_turn_as_warning_is_still_ignored() -> None:
    """Guard: a second hold with ``clash_ok=True`` in the same turn (before the caller has heard
    the warning) is still released and answered with ``CLASH_NOT_HELD_PREFIX``."""
    backend = _dentist_world()
    model = ReadingModel(
        [
            _hold("call_hold_1"),
            _call("hold_create_booking", "call_hold_2", **{**HOLD, "clash_ok": True}),
            AIMessage(content=WARNING),
        ]
    )
    _graph, first = await _first_turn(backend, model, "u1:clash-ok-same-turn")

    assert "__interrupt__" not in first
    assert str(_answer(first["messages"], "call_hold_2").content).startswith(CLASH_NOT_HELD_PREFIX)
    assert backend._holds == {}
    assert len(model.seen) == 3


async def test_clash_ok_honoured_after_fx06_warning() -> None:
    """After the FX-06 warning has reached the caller, ``clash_ok=True`` holds at once with no
    clash sentence in the readback and no duplicate card."""
    backend = _dentist_world()
    model = ReadingModel(
        [
            _hold("call_hold_1"),
            AIMessage(content=WARNING),
            _call("hold_create_booking", "call_hold_2", **{**HOLD, "clash_ok": True}),
            AIMessage(content="Booked."),
        ]
    )
    graph, _ = await _first_turn(backend, model, "u1:clash-ok-after-fx06")
    config = _config("u1:clash-ok-after-fx06")

    second = await graph.ainvoke({"messages": [HumanMessage(content="Book 3 anyway.")]}, config)
    readback = second["__interrupt__"][0].value
    assert readback["summary"] == READBACK
    assert "clash_cards" not in readback
    assert len(model.seen) == 3

    await graph.ainvoke(Command(resume="Yes."), config=config)
    (booking,) = await backend.my_bookings(USER)
    assert booking.status is BookingStatus.CONFIRMED
    assert booking.start_at == MONDAY_3PM
    assert len(model.seen) == 4


async def test_clash_ok_honoured_after_check_schedule_conflicts_warning() -> None:
    """After ``check_schedule_conflicts`` reported the clash and the agent named it to the caller,
    ``clash_ok=True`` holds at once with the clash sentence omitted and the card shown once."""
    backend = _dentist_world()
    check = _call(
        "check_schedule_conflicts",
        "call_check",
        business_id="biz_salon_1",
        service="Men's Haircut",
        start_at=MONDAY_3PM.isoformat(),
        location_id="loc_bne_valley",
    )
    hold_ok = _call("hold_create_booking", "call_hold", **{**HOLD, "clash_ok": True})
    model = ReadingModel([check, AIMessage(content=WARNING), hold_ok, AIMessage(content="Booked.")])
    graph, first = await _first_turn(backend, model, "u1:clash-ok-after-check")
    config = _config("u1:clash-ok-after-check")
    assert "__interrupt__" not in first
    assert len(model.seen) == 2

    second = await graph.ainvoke({"messages": [HumanMessage(content="Book 3 anyway.")]}, config)
    readback = second["__interrupt__"][0].value
    assert readback["summary"].startswith("Shall I book"), readback["summary"]
    assert "Dentist" not in readback["summary"]
    (card,) = readback["clash_cards"]
    assert card["title"] == "Dentist"
    assert await backend.my_bookings(USER) == []
    assert len(model.seen) == 3

    await graph.ainvoke(Command(resume="Yes."), config=config)
    (booking,) = await backend.my_bookings(USER)
    assert booking.start_at == MONDAY_3PM
    assert len(model.seen) == 4


async def test_clash_ok_without_prior_warning_is_ignored_on_reschedule() -> None:
    """Guard applies to ``hold_reschedule_booking`` too: unwarned ``clash_ok=True`` is released."""
    backend = _dentist_world()
    # Seed an existing booking at Tuesday 10:00 that the caller wants to move onto Monday 3pm.
    tue_10am = datetime(2026, 7, 21, 10, 0, tzinfo=BRISBANE)
    hold_seed = await backend.create_hold(
        USER,
        HoldAction.CREATE,
        business_id="biz_salon_1",
        service="Men's Haircut",
        staff_name=None,
        start_at=tue_10am,
        location_id="loc_bne_valley",
    )
    booking = await backend.confirm_hold(USER, hold_seed.hold_id, "seed-resched")
    resched_args = {
        "booking_ref": booking.booking_ref,
        "new_start_at": MONDAY_3PM.isoformat(),
        "clash_ok": True,
    }
    resched_call = _call("hold_reschedule_booking", "call_resched", **resched_args)
    model = ReadingModel([resched_call, AIMessage(content=WARNING)])
    graph = build_graph(backend, checkpointer=InMemorySaver(), model_factory=lambda t, x: model)
    config = _config("u1:clash-ok-resched")
    first = await graph.ainvoke(
        {
            "messages": [
                *caller_picked({"name": "hold_reschedule_booking", "args": resched_args}),
                HumanMessage(content="Move my haircut to Monday at 3pm."),
            ],
            "pending_confirmation": None,
        },
        config=config,
    )
    assert "__interrupt__" not in first
    assert str(_answer(first["messages"], "call_resched").content).startswith(CLASH_NOT_HELD_PREFIX)
    assert backend._holds == {}
    assert len(model.seen) == 2


async def test_the_other_times_are_the_nearest_first() -> None:
    from concierge.tools import capabilities

    backend = StubBackend(now=NOW)
    backend.set_data_consent(DataConsentKind.CALENDAR, True)
    backend.seed_calendar_item(
        title="Dentist",
        start_at=datetime(2026, 7, 20, 14, 30, tzinfo=BRISBANE),
        end_at=datetime(2026, 7, 20, 15, 30, tzinfo=BRISBANE),
    )
    hold = await capabilities.hold_create_booking(
        USER, backend, "biz_salon_1", "Men's Haircut", None, MONDAY_3PM, "loc_bne_valley"
    )
    # 14:00 would run into the dentist at half past two; 16:00 is an hour off, 13:00 two.
    assert hold.free_instead == [
        datetime(2026, 7, 20, 16, 0, tzinfo=BRISBANE),
        datetime(2026, 7, 20, 13, 0, tzinfo=BRISBANE),
    ]


async def test_cl01_check_schedule_conflicts_returns_free_instead_on_calendar_overlap() -> None:
    """FX-06 follow-up (CL-01, CL-07): when check_schedule_conflicts finds a calendar overlap,
    the verdict carries the up-to-2 nearest non-clashing times in free_instead so the agent can
    offer them in the same turn, matching hold_create_booking."""
    import json

    from concierge.tools import build_tools
    from concierge.tools.handles import InMemoryHandleStore

    backend = _dentist_world()
    tools = {t.name: t for t in build_tools(backend, handle_store=InMemoryHandleStore())}
    message = await tools["check_schedule_conflicts"].ainvoke(
        {
            "name": "check_schedule_conflicts",
            "args": {
                "business_id": "biz_salon_1",
                "service": "Men's Haircut",
                "start_at": MONDAY_3PM.isoformat(),
                "location_id": "loc_bne_valley",
            },
            "id": "call_check_cl01",
            "type": "tool_call",
        },
        _config("u1:cl01-check"),
    )
    verdict = json.loads(str(message.content))
    assert verdict["clash"] is False
    assert verdict["calendar_overlaps"] == ['This time overlaps your event "Dentist", 15:00–16:00.']
    assert verdict["free_instead"] == [
        {"time": "two", "start_at": "2026-07-20T14:00:00+10:00"},
        {"time": "four", "start_at": "2026-07-20T16:00:00+10:00"},
    ]
    assert "still offer to book" in verdict["next_step"]
    assert "free_instead" in verdict["next_step"]
    assert "ref" not in json.dumps(verdict)


async def test_check_schedule_conflicts_free_instead_avoids_event_span_and_orders_nearest() -> None:
    """check_schedule_conflicts uses the same nearest-first, non-overlapping filter as holds."""
    from concierge.tools import capabilities

    backend = StubBackend(now=NOW)
    backend.set_data_consent(DataConsentKind.CALENDAR, True)
    backend.seed_calendar_item(
        title="Dentist",
        start_at=datetime(2026, 7, 20, 14, 30, tzinfo=BRISBANE),
        end_at=datetime(2026, 7, 20, 15, 30, tzinfo=BRISBANE),
    )
    report = await capabilities.check_schedule_conflicts(
        USER,
        backend,
        start_at=MONDAY_3PM,
        business_id="biz_salon_1",
        service="Men's Haircut",
        location_id="loc_bne_valley",
    )
    assert report.free_instead == [
        datetime(2026, 7, 20, 16, 0, tzinfo=BRISBANE),
        datetime(2026, 7, 20, 13, 0, tzinfo=BRISBANE),
    ]


async def test_check_schedule_conflicts_omits_free_instead_when_nothing_else_free_or_no_consent() -> (
    None
):
    import json

    from concierge.tools import build_tools
    from concierge.tools.handles import InMemoryHandleStore

    full_day = _dentist_world()
    full_day.seed_calendar_item(
        title="All day block",
        start_at=datetime(2026, 7, 20, 8, 0, tzinfo=BRISBANE),
        end_at=datetime(2026, 7, 20, 20, 0, tzinfo=BRISBANE),
    )
    tools = {t.name: t for t in build_tools(full_day, handle_store=InMemoryHandleStore())}
    message = await tools["check_schedule_conflicts"].ainvoke(
        {
            "name": "check_schedule_conflicts",
            "args": {
                "business_id": "biz_salon_1",
                "service": "Men's Haircut",
                "start_at": MONDAY_3PM.isoformat(),
                "location_id": "loc_bne_valley",
            },
            "id": "call_check_full",
            "type": "tool_call",
        },
        _config("u1:cl01-full"),
    )
    verdict = json.loads(str(message.content))
    assert "free_instead" not in verdict
    assert "still offer to book" in verdict["next_step"]

    no_consent = StubBackend(now=NOW)
    no_consent.seed_calendar_item(
        title="Dentist", start_at=MONDAY_3PM, end_at=MONDAY_3PM + timedelta(hours=1)
    )
    tools2 = {t.name: t for t in build_tools(no_consent, handle_store=InMemoryHandleStore())}
    message2 = await tools2["check_schedule_conflicts"].ainvoke(
        {
            "name": "check_schedule_conflicts",
            "args": {
                "business_id": "biz_salon_1",
                "service": "Men's Haircut",
                "start_at": MONDAY_3PM.isoformat(),
                "location_id": "loc_bne_valley",
            },
            "id": "call_check_nc",
            "type": "tool_call",
        },
        _config("u1:cl01-nc"),
    )
    assert json.loads(str(message2.content)) == {"clash": False}
