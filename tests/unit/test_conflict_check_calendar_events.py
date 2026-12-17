"""The conflict check warns about a busy event of the caller's that overlaps the slot, and the
booking can still go ahead (squoot-calendar FR-030, the concierge's half, and SC-003;
Orkateq/squoot#1705).

Go's schedule check reports such an overlap in ``clashes[]`` with code ``calendar_event_overlap``,
the item's id and occurrence, and a message naming the event — never an appointment id
(``openapi.yaml`` as of #1691, ``ScheduleClash``). Free, cancelled, task and reminder overlaps are
left out by Go itself. #1697, which emits the code, is still being built, so its answer is mocked
here in that shape, through the real ``HttpxTransport``.

The event's title is the caller's calendar data, so it reaches the model only while their
calendar consent is granted (INV-009): the consent is read only when Go reports such an overlap.
"""

from __future__ import annotations

import json
from datetime import UTC, datetime, timedelta
from typing import Any

import pytest
from langchain_core.messages import AIMessage, HumanMessage, ToolMessage
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.types import Command

from concierge.brain.graph import build_graph
from concierge.tools import build_tools, capabilities
from concierge.tools.backend import StubBackend
from concierge.tools.backend_http import (
    DATA_CONSENTS_PATH,
    HOLDS_PATH,
    PREPAYMENT_QUOTE_PATH,
    SCHEDULE_CHECK_PATH,
)
from concierge.tools.contracts import BookingStatus, DataConsentKind, Hold
from concierge.tools.handles import InMemoryHandleStore
from concierge.tools.principal import PRINCIPAL_CONFIG_KEY, Principal
from tests.unit._caller_picked import caller_picked
from tests.unit.test_backend_http_writes import (
    ALICE,
    APPT_MOVED,
    BIZ,
    CALL,
    CLASH_NEXT_STEP,
    LOC,
    LOCAL_START_TEXT,
    PLAIN_SUMMARY,
    REF_MOVED,
    SHORTFALL_SENTENCE,
    START,
    TIMED,
    TOOL,
    Server,
    _appointment,
    _catalog,
    _check,
    _invoke,
    _verdict,
    _visit,
    make_backend,
)

DINNER_ID = "dddddddd-dddd-4ddd-8ddd-dddddddddddd"
DINNER_MESSAGE = "This time overlaps Dinner with Sam, 19:00 to 21:00."
# The readback says it with its times in words, never Go's 24-hour clock (golden Q05; owner
# decision 2026-12-12, CL-05): `test_clash_spoken_once.py`.
DINNER_SAID = 'Overlaps "Dinner with Sam" at seven in the evening.'
EVENT_CLASH = {
    "code": "calendar_event_overlap",
    "calendar_item_id": DINNER_ID,
    "recurrence_id": None,
    "message": DINNER_MESSAGE,
}


def _consents(calendar: bool | None) -> dict[str, Any]:
    """Go's ``GET /me/data-consents``; ``None`` leaves the calendar kind out (never given)."""
    rows = [] if calendar is None else [{"kind": "calendar", "granted": calendar}]
    return {"items": [*rows, {"kind": "bookings", "granted": True}]}


GRANTED = _consents(True)


def _event_check(*clashes: dict[str, Any], **overrides: Any) -> dict[str, Any]:
    """Go's check of a slot the caller has no booking near, with ``clashes`` (the dinner's by
    default)."""
    return _check(
        day=[], previous=None, clashes=list(clashes) if clashes else [EVENT_CLASH], **overrides
    )


def _consent_reads(server: Server) -> int:
    return sum(1 for r in server.requests if r.url.path == DATA_CONSENTS_PATH)


# --- the warning, and the booking still offered -------------------------------------------------


async def test_a_busy_event_over_the_slot_is_a_warning_that_still_offers_the_booking() -> None:
    server = Server(_event_check(), consents=GRANTED)

    verdict = await _verdict(server)

    assert verdict["clash"] is False, "an event never blocks the booking"
    assert verdict["calendar_overlaps"] == [DINNER_MESSAGE]
    assert "still offer to book" in verdict["next_step"]
    assert _consent_reads(server) == 1


async def test_an_event_overlap_carries_no_ref_and_no_identifier_of_the_item() -> None:
    verdict = await _verdict(Server(_event_check(), consents=GRANTED))

    text = json.dumps(verdict)
    assert "ref" not in text
    assert DINNER_ID not in text
    assert "recurrence" not in text


async def test_after_the_warning_the_booking_is_still_proposed_over_the_real_client() -> None:
    server = Server(_event_check(), consents=GRANTED)
    catalog, _ = _catalog(server)

    warned = json.loads((await _invoke(catalog, TOOL, **TIMED)).content)
    proposed = await _invoke(
        catalog,
        "hold_create_booking",
        business_id=BIZ,
        service="Men's Haircut",
        staff_name="Marcus",
        start_at=LOCAL_START_TEXT,
        location_id=LOC,
    )

    assert warned["calendar_overlaps"] == [DINNER_MESSAGE]
    assert "Proposed, not yet booked" in proposed.content
    assert len(server.proposals) == 1


async def test_beside_a_booking_clash_the_booking_has_its_ref_and_the_event_has_none() -> None:
    server = Server(
        _check(
            day=[_visit(APPT_MOVED, "2026-07-17T01:45:00Z", "2026-07-17T02:15:00Z", overlaps=True)],
            overlaps=[APPT_MOVED],
            previous=None,
            clashes=[
                {"code": "overlap", "appointment_id": APPT_MOVED, "message": "Overlaps a haircut."},
                {**EVENT_CLASH, "appointment_id": APPT_MOVED},
            ],
        ),
        appointments=[
            _appointment(APPT_MOVED, REF_MOVED, "2026-07-17T01:45:00Z", "2026-07-17T02:15:00Z")
        ],
        consents=GRANTED,
    )

    verdict = await _verdict(server)

    assert verdict["clash"] is True
    assert [sorted(entry) for entry in verdict["with"]] == [["business", "ref", "service", "when"]]
    assert verdict["calendar_overlaps"] == [DINNER_MESSAGE]
    assert verdict["next_step"].startswith(CLASH_NEXT_STEP)
    assert "calendar_overlaps" in verdict["next_step"]
    assert "Overlaps a haircut." not in json.dumps(verdict), "a booking clash is said from `day`"


async def test_the_same_event_reported_twice_is_said_once() -> None:
    verdict = await _verdict(Server(_event_check(EVENT_CLASH, EVENT_CLASH), consents=GRANTED))

    assert verdict["calendar_overlaps"] == [DINNER_MESSAGE]


async def test_an_event_overlap_with_no_message_still_warns_without_naming_it() -> None:
    clash = {**EVENT_CLASH, "message": ""}

    verdict = await _verdict(Server(_event_check(clash), consents=GRANTED))

    assert verdict["calendar_overlaps"] == [
        "This time overlaps something in the caller's calendar."
    ]


# --- INV-009: only behind the calendar consent --------------------------------------------------


async def test_with_the_calendar_consent_withdrawn_or_never_given_nothing_of_the_event_is_said() -> (
    None
):
    for consents in (_consents(False), _consents(None)):
        server = Server(_event_check(), consents=consents)

        verdict = await _verdict(server)

        assert verdict == {"clash": False}
        assert _consent_reads(server) == 1, "the consent must actually have been asked"


async def test_a_consent_that_cannot_be_read_says_nothing_of_the_event() -> None:
    server = Server(_event_check())  # the consents route answers 404

    verdict = await _verdict(server)

    assert verdict == {"clash": False}
    assert "Dinner" not in json.dumps(verdict)
    assert _consent_reads(server) == 1


async def test_with_no_event_overlap_the_consent_is_not_even_read() -> None:
    server = Server(
        _event_check(
            {"code": "too_far", "appointment_id": APPT_MOVED, "message": "Too far to drive."},
            {"code": "overlap", "message": "Overlaps."},
        ),
        consents=GRANTED,
    )

    verdict = await _verdict(server)

    assert verdict == {"clash": False}
    assert _consent_reads(server) == 0


async def test_malformed_clashes_never_make_the_check_unreadable() -> None:
    server = Server(
        _event_check("junk", {"message": "no code"}, {**EVENT_CLASH, "message": 7}),  # type: ignore[arg-type]
        consents=GRANTED,
    )

    verdict = await _verdict(server)

    assert verdict["clash"] is False
    assert verdict["calendar_overlaps"] == [
        "This time overlaps something in the caller's calendar."
    ]


# --- the reply, through the real graph ----------------------------------------------------------


class ReadingModel:
    """A scripted model that keeps what it was given on each call."""

    def __init__(self, responses: list[AIMessage]) -> None:
        self._responses = list(responses)
        self.seen: list[list[Any]] = []

    async def ainvoke(self, messages: Any, config: Any = None, **kwargs: Any) -> AIMessage:
        self.seen.append(list(messages))
        if self._responses:
            return self._responses.pop(0)
        return AIMessage(content="Anything else?")


def _call(name: str, call_id: str, **args: Any) -> AIMessage:
    return AIMessage(
        content="", tool_calls=[{"name": name, "args": args, "id": call_id, "type": "tool_call"}]
    )


async def test_the_reply_warns_about_the_dinner_and_the_booking_is_still_proposed() -> None:
    """DoD: a busy "Dinner" 19:00-21:00 and a slot at 20:00 — the reply is written from the warning
    and an offer to book, and the caller's yes still reaches a proposal."""
    server = Server(_event_check(), consents=GRANTED)
    model = ReadingModel(
        [
            _call("check_schedule_conflicts", "call_check", **TIMED),
            AIMessage(content="That overlaps your dinner with Sam. Shall I book it anyway?"),
            _call(
                "hold_create_booking",
                "call_hold",
                business_id=BIZ,
                service="Men's Haircut",
                staff_name="Marcus",
                start_at=LOCAL_START_TEXT,
                location_id=LOC,
            ),
        ]
    )
    graph = build_graph(
        make_backend(server), checkpointer=InMemorySaver(), model_factory=lambda tier, tools: model
    )
    config = {"configurable": {**CALL["configurable"], "thread_id": "alice:dinner"}}

    picked = caller_picked(
        {
            "name": "hold_create_booking",
            "args": {"service": "Men's Haircut", "start_at": LOCAL_START_TEXT},
        }
    )
    first = await graph.ainvoke({"messages": picked, "pending_confirmation": None}, config=config)
    (checked,) = [
        m
        for m in first["messages"]
        if isinstance(m, ToolMessage) and m.tool_call_id == "call_check"
    ]
    written_from = " ".join(str(m.content) for m in model.seen[-1])
    assert DINNER_MESSAGE in written_from
    assert "still offer to book" in json.loads(str(checked.content))["next_step"]
    assert "dinner" in first["messages"][-1].content.lower()

    second = await graph.ainvoke(
        {"messages": [HumanMessage(content="Yes, book it anyway.")]}, config=config
    )
    assert "__interrupt__" in second, "the booking waits on the caller's yes, as every booking does"
    assert len(server.proposals) == 1


# --- the confirmation question names it too ----------------------------------------------------
#
# The proposal path runs the same schedule check before it asks for a hold, so Go's clashes are
# already in hand there: no second check, and the consent is read only when an event overlaps.


async def _propose(server: Server) -> Hold:
    return await capabilities.hold_create_booking(
        ALICE, make_backend(server), BIZ, "Men's Haircut", "Marcus", START, LOC
    )


async def test_the_confirmation_question_names_the_busy_event_and_still_asks_to_book() -> None:
    server = Server(_event_check(), consents=GRANTED)

    hold = await _propose(server)

    assert hold.summary == f"{DINNER_SAID} {PLAIN_SUMMARY}"
    assert hold.summary.endswith("?"), "it is still the question the caller says yes to"
    assert [r.url.path for r in server.writes] == [
        SCHEDULE_CHECK_PATH,
        HOLDS_PATH,
        PREPAYMENT_QUOTE_PATH,
    ]
    assert _consent_reads(server) == 1
    assert DINNER_ID not in hold.summary


async def test_the_busy_event_is_said_ahead_of_a_driving_shortfall() -> None:
    server = Server(_check(clashes=[EVENT_CLASH]), consents=GRANTED)

    hold = await _propose(server)

    # Over 30 words, so the drop order runs (golden CL-07, round 5 FX-07): the staff member's
    # name, then the event time's part of the day. The event's title and time, the shortfall and
    # the new time stay.
    cut = PLAIN_SUMMARY.replace(" with Marcus ", " ", 1)
    assert hold.summary == f'Overlaps "Dinner with Sam" at seven. {SHORTFALL_SENTENCE} {cut}'


@pytest.mark.parametrize(
    "consents",
    [_consents(False), _consents(None), None],
    ids=["withdrawn", "never given", "unreadable"],
)
async def test_without_the_calendar_consent_the_question_says_nothing_of_the_event(
    consents: dict[str, Any] | None,
) -> None:
    server = Server(_event_check(), consents=consents)

    hold = await _propose(server)

    assert hold.summary == PLAIN_SUMMARY
    assert len(server.proposals) == 1, "the booking is still offered"


async def test_an_event_with_no_message_is_still_mentioned_in_the_callers_words() -> None:
    unnamed = {"code": "calendar_event_overlap", "calendar_item_id": DINNER_ID, "message": " "}
    server = Server(_event_check(unnamed), consents=GRANTED)

    hold = await _propose(server)

    assert hold.summary == f"This time overlaps something in your calendar. {PLAIN_SUMMARY}"


async def test_a_proposal_with_no_event_overlap_reads_no_consent() -> None:
    server = Server(_check(day=[], previous=None), consents=GRANTED)

    hold = await _propose(server)

    assert hold.summary == PLAIN_SUMMARY
    assert _consent_reads(server) == 0


# --- the stub answers the same way --------------------------------------------------------------


NOW = datetime(2026, 7, 17, 12, 0, tzinfo=UTC)
SLOT = datetime(2026, 7, 17, 15, 0, tzinfo=UTC)
STUB_TIMED = {
    "start_at": SLOT.isoformat(),
    "business_id": "biz_salon_1",
    "service": "Men's Haircut",
    "location_id": "loc_bne_valley",
}


async def _stub_verdict(backend: StubBackend) -> dict[str, Any]:
    tools = {t.name: t for t in build_tools(backend, handle_store=InMemoryHandleStore())}
    config = {"configurable": {PRINCIPAL_CONFIG_KEY: Principal(user_id="u1"), "thread_id": "u1:s"}}
    message = await tools[TOOL].ainvoke(
        {"name": TOOL, "args": STUB_TIMED, "id": "c", "type": "tool_call"}, config
    )
    answer: dict[str, Any] = json.loads(str(message.content))
    return answer


def _seed(backend: StubBackend, title: str, **kwargs: Any) -> None:
    backend.seed_calendar_item(
        title=title, start_at=SLOT - timedelta(hours=1), end_at=SLOT + timedelta(hours=1), **kwargs
    )


async def test_the_stub_warns_about_a_busy_event_only_behind_the_consent() -> None:
    backend = StubBackend(now=NOW)
    _seed(backend, "Dinner with Sam")

    before = await _stub_verdict(backend)
    backend.set_data_consent(DataConsentKind.CALENDAR, True)
    after = await _stub_verdict(backend)

    assert "calendar_overlaps" not in before
    assert after["clash"] is False
    assert after["calendar_overlaps"] == [STUB_DINNER]


async def test_the_stub_says_the_busy_event_and_its_time_as_go_does() -> None:
    """Go's ``eventOverlapMessage`` names the event AND its time on the slot's clock ("This time
    overlaps your event "Dinner", 19:00–21:00."), so the readback can say what clashes and when
    (golden CL-01, owner decision 2026-12-12). The stub says the same sentence."""
    backend = StubBackend(now=NOW)
    backend.set_data_consent(DataConsentKind.CALENDAR, True)
    _seed(backend, "Dentist  check-up")

    answer = await _stub_verdict(backend)

    # The slot is 15:00 UTC at a Brisbane location (UTC+10): the event is 00:00–02:00 there.
    assert answer["calendar_overlaps"] == [
        'This time overlaps your event "Dentist check-up", 00:00–02:00.'
    ]


async def test_the_stub_leaves_out_cancelled_events_tasks_and_reminders() -> None:
    backend = StubBackend(now=NOW)
    backend.set_data_consent(DataConsentKind.CALENDAR, True)
    _seed(backend, "Called-off dinner", status="cancelled")
    _seed(backend, "Pay rent", kind="reminder")
    _seed(backend, "Do taxes", kind="task")

    assert "calendar_overlaps" not in await _stub_verdict(backend)


STUB_HOLD = {
    "business_id": "biz_salon_1",
    "service": "Men's Haircut",
    "staff_name": "Geoffrey",
    "start_at": SLOT.isoformat(),
    "location_id": "loc_bne_valley",
}
STUB_DINNER = 'This time overlaps your event "Dinner with Sam", 00:00–02:00.'
STUB_DINNER_SAID = 'Overlaps "Dinner with Sam" at midnight.'
STUB_DINNER_CUT = 'Overlaps "Dinner with Sam" at midnight.'
"""The sentence once a readback over 30 words has given up all it may (golden CL-07): the event's
time is never given up (round 5, FX-07)."""


async def test_the_gate_asks_about_the_dinner_and_a_yes_still_books_it() -> None:
    """DoD: the busy event is said before anything asks to book over it (golden round 5, FX-06:
    warned first, with other times, and no readback); the caller still choosing the time is held
    and read back without the clash, and their yes commits."""
    backend = StubBackend(now=NOW)
    backend.set_data_consent(DataConsentKind.CALENDAR, True)
    _seed(backend, "Dinner with Sam")
    model = ReadingModel(
        [
            _call("hold_create_booking", "call_hold", **STUB_HOLD),
            AIMessage(content="That overlaps your dinner with Sam at midnight. Still book it?"),
            _call("hold_create_booking", "call_hold_2", **STUB_HOLD),
            AIMessage(content="Booked."),
        ]
    )
    graph = build_graph(
        backend, checkpointer=InMemorySaver(), model_factory=lambda tier, tools: model
    )
    user = Principal(user_id="u1")
    config = {"configurable": {PRINCIPAL_CONFIG_KEY: user, "thread_id": "u1:dinner-gate"}}

    first = await graph.ainvoke(
        {
            "messages": caller_picked({"name": "hold_create_booking", "args": STUB_HOLD}),
            "pending_confirmation": None,
        },
        config=config,
    )
    assert "__interrupt__" not in first, "warned first: no readback over an unheard clash"
    assert await backend.my_bookings(user) == []

    second = await graph.ainvoke(
        {"messages": [HumanMessage(content="Yes, book it anyway.")]}, config=config
    )
    payload = second["__interrupt__"][0].value
    assert payload["type"] == "confirm_booking"
    assert payload["summary"].startswith("Shall I book a"), "the clash was said once already"
    assert len(payload["summary"].split()) <= 30
    assert await backend.my_bookings(user) == []

    await graph.ainvoke(Command(resume={"confirmed": True}), config=config)

    (booking,) = await backend.my_bookings(user)
    assert booking.status is BookingStatus.CONFIRMED


async def test_a_move_onto_a_busy_event_is_asked_about_only_behind_the_consent() -> None:
    backend = StubBackend(now=NOW)
    user = Principal(user_id="u1")
    # Days ahead: a booking inside the cancellation window cannot be moved online at all.
    first = await capabilities.hold_create_booking(
        user,
        backend,
        "biz_salon_1",
        "Men's Haircut",
        "Geoffrey",
        SLOT + timedelta(days=3),
        "loc_bne_valley",
    )
    booking = await backend.confirm_hold(user, first.hold_id, "k1")
    new = SLOT + timedelta(days=4)
    backend.seed_calendar_item(
        title="Dinner with Sam", start_at=new - timedelta(hours=1), end_at=new + timedelta(hours=1)
    )

    quiet = await capabilities.hold_reschedule_booking(user, backend, booking.booking_ref, new)
    await backend.release_hold(user, quiet.hold_id)
    backend.set_data_consent(DataConsentKind.CALENDAR, True)
    told = await capabilities.hold_reschedule_booking(user, backend, booking.booking_ref, new)

    assert "Dinner" not in quiet.summary
    # Over 30 words in full, so the staff member goes, then the old clock (its day still says
    # which booking): the new time and the event's title and time stay (round 5, FX-07).
    assert told.summary.startswith(f"{STUB_DINNER_CUT} Shall I move your Men's Haircut")
    assert told.summary.endswith(
        "from Tuesday the twenty-first to " + quiet.summary.split(" to ")[-1]
    )
    assert len(told.summary.split()) <= 30
