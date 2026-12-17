"""A schedule clash is shown as a card and spoken once per call (owner decision 2026-12-12,
golden CL-05).

The clash (a busy calendar event over the slot, or a drive too tight to the booking next to it)
is a card on the caller's screen, and the agent's spoken lines mention it once. When the caller
then says "I'll skip standup, book it anyway", the readback that follows leaves the overlap
sentence out; the card already on screen still carries the clash. The spoken sentence says its
start in words ('Overlaps "Team standup" at three.'), never Go's "15:00–15:15" (Q05).

The CL-05 strings are the golden run's (record ``646efcf69e55``): "Book the usual Monday 3.",
"I'll skip standup, book it anyway.", "Yes.", over a 'Team standup' Mon 20 Jul 15:00 (15 min).
"""

from __future__ import annotations

import json
import re
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any
from zoneinfo import ZoneInfo

import pytest
from fastapi.testclient import TestClient
from langchain_core.messages import AIMessage, HumanMessage, ToolMessage
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.types import Command

from concierge.agent_ui.cards import clash_card
from concierge.api import create_app
from concierge.brain import clashes
from concierge.brain.graph import build_graph
from concierge.evals.run import EVAL_PRINCIPAL, _golden_backend, apply_calendar_fixtures
from concierge.evals.scenario import load_scenario_file
from concierge.tools import capabilities
from concierge.tools.backend import StubBackend
from concierge.tools.capabilities import CLASH_NOT_HELD_PREFIX
from concierge.tools.contracts import BookingStatus, DataConsentKind
from concierge.tools.principal import PRINCIPAL_CONFIG_KEY, Principal
from tests.unit._a2ui import CAPS, a2ui_messages, components
from tests.unit._caller_picked import caller_picked
from tests.unit.test_backend_http_writes import (
    ALICE,
    BIZ,
    LOC,
    PLAIN_SUMMARY,
    START,
    Server,
    _check,
    make_backend,
)
from tests.unit.test_conflict_check_calendar_events import GRANTED, ReadingModel, _call
from tests.unit.test_conversation_log_agents import StreamingScriptedModel

BRISBANE = ZoneInfo("Australia/Brisbane")
NOW = datetime(2026, 7, 17, 0, 0, tzinfo=UTC)  # Friday 10:00 in Brisbane
MONDAY_3PM = datetime(2026, 7, 20, 15, 0, tzinfo=BRISBANE)
STANDUP_END = MONDAY_3PM + timedelta(minutes=15)

HOLD = {
    "business_id": "biz_salon_1",
    "service": "Men's Haircut",
    "staff_name": "Marcus",
    "start_at": MONDAY_3PM.isoformat(),
    "location_id": "loc_bne_valley",
}
CHECK = {k: HOLD[k] for k in ("business_id", "service", "start_at", "location_id")}
HOLD_CALL = {"name": "hold_create_booking", "args": HOLD}

SPOKEN_CLASH = 'Overlaps "Team standup" at three.'
READBACK = (
    "Shall I book a Men's Haircut with Marcus at Sharp and Co. Barbers on Monday the twentieth "
    "at three, sixty-five Australian dollars?"
)

# The golden run's caller lines (CL-05).
BOOK_THE_USUAL = "Book the usual Monday 3."
BOOK_IT_ANYWAY = "I'll skip standup, book it anyway."


def _standup_world() -> StubBackend:
    backend = StubBackend(now=NOW)
    backend.set_data_consent(DataConsentKind.CALENDAR, True)
    backend.seed_calendar_item(title="Team standup", start_at=MONDAY_3PM, end_at=STANDUP_END)
    return backend


def _config(thread: str) -> dict[str, Any]:
    return {"configurable": {PRINCIPAL_CONFIG_KEY: Principal(user_id="u1"), "thread_id": thread}}


def _hold(call_id: str) -> AIMessage:
    return _call("hold_create_booking", call_id, **HOLD)


# --- the first mention, in words ------------------------------------------------------------------


async def test_the_first_readback_speaks_the_clash_once_in_spoken_times() -> None:
    hold = await capabilities.hold_create_booking(
        Principal(user_id="u1"),
        _standup_world(),
        "biz_salon_1",
        "Men's Haircut",
        "Marcus",
        MONDAY_3PM,
        "loc_bne_valley",
    )

    assert hold.summary == f"{SPOKEN_CLASH} {READBACK}"
    assert "15:00" not in hold.summary
    assert len(hold.summary.split()) <= 30, "the readback with its clash still fits Q01"
    (clash,) = hold.clashes
    assert clash.kind == "calendar_event"
    assert clash.title == "Team standup"
    assert (clash.start_at, clash.end_at) == (MONDAY_3PM, STANDUP_END)
    assert clash.slot_start_at == MONDAY_3PM
    assert clash.slot_end_at == MONDAY_3PM + timedelta(minutes=45)
    assert clash.sentence == SPOKEN_CLASH


# --- spoken once, through the real graph ----------------------------------------------------------


async def test_after_book_it_anyway_the_readback_has_no_overlap_sentence() -> None:
    """The first hold met the standup the caller had not heard of: it was warned of, not read
    back (golden round 5, FX-06). Then "I'll skip standup, book it anyway" holds the same time: the
    readback is the plain question, and no second card."""
    backend = _standup_world()
    model = ReadingModel(
        [
            _hold("call_hold_1"),
            AIMessage(content="Monday at three overlaps your Team standup. Still book three?"),
            _hold("call_hold_2"),
            AIMessage(content="Booked."),
        ]
    )
    graph = build_graph(backend, checkpointer=InMemorySaver(), model_factory=lambda t, tools: model)
    config = _config("u1:cl05-readback")

    first = await graph.ainvoke(
        {
            "messages": [*caller_picked(HOLD_CALL), HumanMessage(content=BOOK_THE_USUAL)],
            "pending_confirmation": None,
        },
        config=config,
    )
    assert "__interrupt__" not in first, "warned first, never read back over an unheard clash"
    warned = next(
        m
        for m in first["messages"]
        if isinstance(m, ToolMessage) and m.tool_call_id == "call_hold_1"
    )
    assert str(warned.content).startswith(CLASH_NOT_HELD_PREFIX)
    (card,) = warned.artifact["clashes"]
    assert card["title"] == "Team standup" and card["kind"] == "calendar_event"

    again = await graph.ainvoke({"messages": [HumanMessage(content=BOOK_IT_ANYWAY)]}, config=config)

    readback = again["__interrupt__"][0].value
    assert readback["summary"] == READBACK, "the clash is not spoken a second time"
    assert "clash_cards" not in readback, "the card is already on screen"
    await graph.ainvoke(Command(resume="Yes."), config=config)

    (booking,) = await backend.my_bookings(Principal(user_id="u1"))
    assert booking.status is BookingStatus.CONFIRMED
    assert booking.start_at == MONDAY_3PM
    # One model call per step: hold, the warning, hold again, reply to the commit. A replay of a
    # node on resume never called the model again.
    assert len(model.seen) == 4

    # What was said is recorded on the first hold's tool answer, as hashed marks: no new
    # graph-state key (INV-001), and no title or id in the record.
    final = (await graph.aget_state(config)).values
    assert set(final) <= {"messages", "pending_confirmation"}
    (answer,) = [
        m
        for m in final["messages"]
        if isinstance(m, ToolMessage) and m.tool_call_id == "call_hold_1"
    ]
    record = answer.response_metadata[clashes.CLASH_RECORD_KEY]
    assert len(record["spoken"]) == len(record["shown"]) == 1
    assert "standup" not in json.dumps(record).casefold()


async def test_a_clash_the_agent_already_named_after_the_check_is_not_read_back_again() -> None:
    """The CL-05 reference: turn 1 checks and mentions the standup; turn 2 holds 3pm and reads it
    back without the clash; the card is shown then, the first time the clash reaches a hold."""
    backend = _standup_world()
    model = ReadingModel(
        [
            _call("check_schedule_conflicts", "call_check", **CHECK),
            AIMessage(content="Monday at three overlaps your Team standup. Still want three?"),
            _hold("call_hold"),
            AIMessage(content="Booked."),
        ]
    )
    graph = build_graph(backend, checkpointer=InMemorySaver(), model_factory=lambda t, tools: model)
    config = _config("u1:cl05-reference")

    first = await graph.ainvoke(
        {
            "messages": [*caller_picked(HOLD_CALL), HumanMessage(content=BOOK_THE_USUAL)],
            "pending_confirmation": None,
        },
        config=config,
    )
    assert "__interrupt__" not in first
    second = await graph.ainvoke(
        {"messages": [HumanMessage(content=BOOK_IT_ANYWAY)]}, config=config
    )

    readback = second["__interrupt__"][0].value
    assert readback["summary"] == READBACK
    (card,) = readback["clash_cards"]
    assert card["title"] == "Team standup"
    await graph.ainvoke(Command(resume="Yes."), config=config)
    (booking,) = await backend.my_bookings(Principal(user_id="u1"))
    assert booking.status is BookingStatus.CONFIRMED
    assert len(model.seen) == 4


async def test_a_check_the_agent_never_spoke_of_is_warned_of_before_any_readback() -> None:
    """Only the agent's own words, in an earlier turn, count: a check whose clash the reply never
    named, then a hold in the same turn, is warned of with other times, not read back (golden
    round 5, FX-06)."""
    backend = _standup_world()
    model = ReadingModel(
        [
            _call("check_schedule_conflicts", "call_check", **CHECK),
            _hold("call_hold"),
        ]
    )
    graph = build_graph(backend, checkpointer=InMemorySaver(), model_factory=lambda t, tools: model)

    first = await graph.ainvoke(
        {
            "messages": [*caller_picked(HOLD_CALL), HumanMessage(content=BOOK_THE_USUAL)],
            "pending_confirmation": None,
        },
        config=_config("u1:cl05-unsaid"),
    )

    assert "__interrupt__" not in first
    answer = next(
        m for m in first["messages"] if isinstance(m, ToolMessage) and m.tool_call_id == "call_hold"
    )
    assert str(answer.content).startswith(CLASH_NOT_HELD_PREFIX)
    assert '"Team standup" at three' in str(answer.content)


# --- the card, through the real /v1/chat ---------------------------------------------------------


def _jwt() -> str:
    import base64

    def b64(d: dict[str, Any]) -> str:
        return base64.urlsafe_b64encode(json.dumps(d).encode()).decode().rstrip("=")

    return f"{b64({'alg': 'none', 'typ': 'JWT'})}.{b64({'sub': 'u1'})}.sig"


def _turn(client: TestClient, message: str) -> list[tuple[str, Any]]:
    out: list[tuple[str, Any]] = []
    body = {"session_id": "s1", "message": message, "a2ui_capabilities": CAPS}
    headers = {"Authorization": f"Bearer {_jwt()}"}
    with client.stream("POST", "/v1/chat", headers=headers, json=body) as resp:
        assert resp.status_code == 200, resp.read()
        event = None
        for line in resp.iter_lines():
            if line.startswith("event:"):
                event = line.split(":", 1)[1].strip()
            elif line.startswith("data:") and event:
                out.append((event, json.loads(line.split(":", 1)[1].strip())))
                event = None
    return out


def _clash_cards(events: list[tuple[str, Any]]) -> list[list[dict[str, Any]]]:
    return [
        a2ui_messages(data)
        for name, data in events
        if name == "action"
        and any(
            str((m.get("createSurface") or {}).get("surfaceId", "")).startswith("clash-")
            for m in a2ui_messages(data)
        )
    ]


def _spoken(events: list[tuple[str, Any]]) -> str:
    return " ".join(data["speak"] for name, data in events if name == "confirm")


def test_the_clash_card_is_sent_once_per_clash_and_the_second_readback_omits_it() -> None:
    backend = _standup_world()
    model = StreamingScriptedModel(
        replies=[
            AIMessage(content="", tool_calls=[{**HOLD_CALL, "id": "h1", "type": "tool_call"}]),
            AIMessage(content="That overlaps your Team standup at three. Still book three?"),
            AIMessage(content="", tool_calls=[{**HOLD_CALL, "id": "h2", "type": "tool_call"}]),
            AIMessage(content="Booked."),
        ]
    )
    graph = build_graph(backend, checkpointer=InMemorySaver(), model_factory=lambda t, tools: model)
    client = TestClient(create_app(graph=graph, backend=backend))

    first = _turn(client, "Book a Men's Haircut Monday at 3pm")
    second = _turn(client, BOOK_IT_ANYWAY)
    booked = _turn(client, "Yes.")

    # The warning turn (golden round 5, FX-06): the card, and no readback yet.
    (card,) = _clash_cards(first)
    assert _spoken(first) == ""
    assert _clash_cards(second) == [] and _clash_cards(booked) == []
    assert _spoken(second) == READBACK
    assert "overlap" not in _spoken(second).casefold()
    # The card names the item, its start and end, the kind and the proposed slot.
    model_data = next(m["updateDataModel"]["value"] for m in card if "updateDataModel" in m)
    assert model_data == {
        "clash": {
            "kind": "calendar_event",
            "title": "Team standup",
            "startAt": "2026-07-20T15:00:00+10:00",
            "endAt": "2026-07-20T15:15:00+10:00",
            "allDay": False,
            "timeZone": "Australia/Brisbane",
            "slot": {"startAt": "2026-07-20T15:00:00+10:00", "endAt": "2026-07-20T15:45:00+10:00"},
        }
    }
    texts = [c.get("text") for c in components({"type": "a2ui", "data": {"messages": card}})]
    assert "Team standup" in texts


def test_the_clash_card_passes_the_catalog_for_every_kind() -> None:
    for kind in ("calendar_event", "booking", "travel_gap"):
        messages = clash_card(
            {
                "kind": kind,
                "title": "Team standup",
                "start_at": "2026-07-20T15:00:00+10:00",
                "end_at": "2026-07-20T15:15:00+10:00",
                "all_day": False,
                "timezone": "Australia/Brisbane",
                "slot_start_at": "2026-07-20T15:00:00+10:00",
                "slot_end_at": "2026-07-20T15:45:00+10:00",
                "key": f"{kind}|team standup",
            }
        )
        assert messages is not None
        a2ui_messages({"type": "a2ui", "data": {"messages": messages}})


# --- the HTTP path: Go's 24-hour sentence is said in words ---------------------------------------

GO_STANDUP = {
    "code": "calendar_event_overlap",
    "calendar_item_id": "eeeeeeee-eeee-4eee-8eee-eeeeeeeeeeee",
    "recurrence_id": None,
    "message": 'This time overlaps your event "Team standup", 12:00–12:15.',
}


async def test_gos_overlap_sentence_is_read_back_in_spoken_times() -> None:
    server = Server(_check(day=[], previous=None, clashes=[GO_STANDUP]), consents=GRANTED)

    hold = await capabilities.hold_create_booking(
        ALICE, make_backend(server), BIZ, "Men's Haircut", "Marcus", START, LOC
    )

    assert hold.summary == f'Overlaps "Team standup" at midday. {PLAIN_SUMMARY}'
    (clash,) = hold.clashes
    assert clash.title == "Team standup"
    assert clash.start_at == datetime(2026, 7, 17, 12, 0, tzinfo=BRISBANE)
    assert clash.end_at == datetime(2026, 7, 17, 12, 15, tzinfo=BRISBANE)
    assert GO_STANDUP["calendar_item_id"] not in json.dumps(hold.model_dump(mode="json"))


# --- the golden clash cases' first readbacks fit Q01 and say no clock --------------------------

GOLDEN_V3_SCENARIOS = (
    Path(__file__).parents[2] / "src" / "concierge" / "evals" / "golden" / "v3" / "scenarios"
)
HH_MM = re.compile(r"\d{1,2}:\d{2}")

#: Golden case -> (venue, service, staff, Monday hour, site, the event, Go's sentence for it, said).
CLASH_CASES = {
    "CL-01": (
        "biz_salon_2",
        "Men's Haircut",
        None,
        15,
        None,
        'This time overlaps your event "Dentist", 15:00–16:00.',
        'Overlaps "Dentist" at three.',
    ),
    "CL-05": (
        "biz_salon_1",
        "Men's Haircut",
        "Marcus",
        15,
        "loc_bne_valley",
        'This time overlaps your event "Team standup", 15:00–15:15.',
        SPOKEN_CLASH,
    ),
    "CL-08": (
        "biz_mass_1",
        "Massage",
        None,
        18,
        "loc_bne_newfarm",
        'This time overlaps your event "Dinner with Sam", 18:00–20:00.',
        'Overlaps "Dinner with Sam" at six in the evening.',
    ),
}


@pytest.mark.parametrize("case", sorted(CLASH_CASES))
async def test_a_golden_clash_readback_fits_30_words_and_says_no_clock(case: str) -> None:
    """CL-01, CL-05 and CL-08, in the case's own v3 world and calendar: the first readback leads
    with the compact clash sentence and stays within Q01's 30 words, with no "15:00" (Q05)."""
    biz, service, staff, hour, site, _go, said = CLASH_CASES[case]
    definition = load_scenario_file(GOLDEN_V3_SCENARIOS / f"{case}.json")
    backend = _golden_backend(definition)
    assert backend is not None
    apply_calendar_fixtures(backend, definition)

    hold = await capabilities.hold_create_booking(
        EVAL_PRINCIPAL,
        backend,
        biz,
        service,
        staff,
        datetime(2026, 7, 20, hour, tzinfo=BRISBANE),
        site,
    )

    assert hold.summary.startswith(f"{said} Shall I book")
    assert len(hold.summary.split()) <= 30, hold.summary
    assert not HH_MM.search(hold.summary), hold.summary


@pytest.mark.parametrize("case", sorted(CLASH_CASES))
async def test_gos_sentence_for_a_golden_clash_is_said_as_the_stub_says_it(case: str) -> None:
    """The HTTP path: Go's 24-hour sentence for the same event is rewritten, where the readback is
    assembled, into the very sentence the stub path speaks, so the word count above holds for Go."""
    *_, go, said = CLASH_CASES[case]
    clash = {**GO_STANDUP, "message": go}
    server = Server(_check(day=[], previous=None, clashes=[clash]), consents=GRANTED)

    hold = await capabilities.hold_create_booking(
        ALICE, make_backend(server), BIZ, "Men's Haircut", "Marcus", START, LOC
    )

    assert hold.summary == f"{said} {PLAIN_SUMMARY}"
    assert not HH_MM.search(hold.summary), hold.summary


async def test_gos_travel_sentence_says_its_clock_in_words() -> None:
    tight = {
        "appointment_id": "44444444-4444-4444-8444-444444444444",
        "code": "tight",
        "message": (
            "It's tight here after your Men's Haircut at Sharp and Co. Barbers, which ends at "
            "11:50: the trip takes about 11 min by car, and you have 10 min."
        ),
    }
    server = Server(_check(previous=tight), consents=GRANTED)

    hold = await capabilities.hold_create_booking(
        ALICE, make_backend(server), BIZ, "Men's Haircut", "Marcus", START, LOC
    )

    assert "11:50" not in hold.summary
    assert "which ends at eleven fifty:" in hold.summary
    (clash,) = hold.clashes
    assert clash.kind == "travel_gap"
    assert clash.title == "Men's Haircut at Sharp and Co. Barbers"
    assert clash.end_at == datetime(2026, 7, 17, 11, 50, tzinfo=BRISBANE)


# --- a clash with one of the caller's own bookings: refused, and shown once ----------------------


async def test_a_hold_refused_over_a_booking_shows_the_booking_clash_card_once() -> None:
    backend = StubBackend(now=NOW)
    user = Principal(user_id="u1")
    first = await capabilities.hold_create_booking(
        user, backend, "biz_salon_1", "Men's Haircut", "Marcus", MONDAY_3PM, "loc_bne_valley"
    )
    await backend.confirm_hold(user, first.hold_id, "k1")
    model = StreamingScriptedModel(
        replies=[
            AIMessage(content="", tool_calls=[{**HOLD_CALL, "id": "h1", "type": "tool_call"}]),
            AIMessage(content="You already have a haircut then."),
            AIMessage(content="", tool_calls=[{**HOLD_CALL, "id": "h2", "type": "tool_call"}]),
            AIMessage(content="That time is still taken by your haircut."),
        ]
    )
    graph = build_graph(backend, checkpointer=InMemorySaver(), model_factory=lambda t, tools: model)
    client = TestClient(create_app(graph=graph, backend=backend))

    refused = _turn(client, "Book a Men's Haircut Monday at 3pm")
    again = _turn(client, "Book a Men's Haircut Monday at 3pm anyway")

    (card,) = _clash_cards(refused)
    assert _clash_cards(again) == []
    clash = next(m["updateDataModel"]["value"]["clash"] for m in card if "updateDataModel" in m)
    assert clash["kind"] == "booking"
    assert clash["title"] == "Men's Haircut at Sharp and Co. Barbers"
    assert (clash["startAt"], clash["endAt"]) == (
        "2026-07-20T15:00:00+10:00",
        "2026-07-20T15:45:00+10:00",
    )
    assert not [name for name, _ in refused if name == "confirm"], "nothing was held"


# --- the golden CL-05 run, through the real eval runner and grader --------------------------------


def test_the_golden_cl05_run_says_the_clash_once_and_records_its_card(tmp_path: Any) -> None:
    """The reference conversation scripted through ``python -m concierge.evals``: the check and a
    mention of the standup in turn 1, the hold after "I'll skip standup, book it anyway", the yes.
    The readback carries no overlap sentence, the adapted run shows the clash card, and the code
    grader's spoken-form and length checks pass."""
    from concierge.evals.run import main

    from .test_grading_memory_card import ScriptedModel, _grade

    history = {
        "name": "my_bookings",
        "args": {"include_past": True},
        "id": "c0",
        "type": "tool_call",
    }
    # The venue as the caller's history names it (the run's handles, as in the golden run).
    at = {"business_id": "h_7bbeb6474e2cbdfc4cd85836", "location_id": "h_843fceccb927802e57264c30"}
    times = {
        "service": "Men's Haircut",
        "staff_name": "Marcus",
        "date_from": "2026-07-20",
        "date_to": "2026-07-20",
        "from_time": "14:00",
        "to_time": "17:00",
        **at,
    }
    script = [
        AIMessage(content="", tool_calls=[history]),
        _call("get_availability", "c3", **times),
        _call("check_schedule_conflicts", "c1", **{**CHECK, **at}),
        AIMessage(content="Monday at three overlaps your Team standup. Still book three?"),
        _call("hold_create_booking", "c2", **{**HOLD, **at}),
        AIMessage(content="Booked."),
    ]
    model = ScriptedModel(script)  # one model for both tiers: the script is the call's
    main(
        ["-k", "1", "--golden", "v3", "--scenario", "CL-05", "--trace"],
        model_factory=lambda tier, tools: model,
        record_dir=tmp_path,
    )
    grade = _grade(tmp_path)
    events = grade["run"]["events"]
    readbacks = [e["text"] for e in events if e.get("kind") == "readback"]
    shown = [e for e in events if e.get("name") == "clash_card_shown"]
    checks = {c["id"]: c["pass"] for c in grade["checks"]}

    assert readbacks == [READBACK]
    (card,) = shown
    assert (card["kind"], card["title"]) == ("calendar_event", "Team standup")
    assert (card["start_at"], card["end_at"]) == (
        "2026-07-20T15:00:00+10:00",
        "2026-07-20T15:15:00+10:00",
    )
    assert checks["Q05"] is True and checks["Q01"] is True
    assert checks["B03.1"] is True  # booking 15:00
