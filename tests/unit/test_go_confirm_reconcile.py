"""Go's FINAL ``booking-hold-commit`` build (squoot ``8008d849``, PR #1308): the confirm side (#156).

Bodies are copied from Go's code and OpenAPI, not from this service's contract classes:
``holdConfirmResponse`` (``holdhandler.go:236-246``), ``waitlistEntryResponse``
(``waitlist.go:955-985``), ``WaitlistStatus`` (``waitlist.go:19-32``) and Reconciliation
2026-10-07 §4 of Go's specification.
"""

from __future__ import annotations

import json
from typing import Any

import pytest
from langchain_core.messages import AIMessage, HumanMessage, ToolMessage
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.types import Command

from concierge.brain.graph import _committed_content, build_graph
from concierge.config import LOCATION_CONFIG_KEY
from concierge.tools.backend import CommitOutcomeUnknown
from concierge.tools.contracts import Booking, BookingStatus, WaitlistEntry, WaitlistStatus
from concierge.tools.handles import conversation_id_of, get_handle_store
from concierge.tools.principal import PRINCIPAL_CONFIG_KEY
from tests.unit.test_backend_http_commit import (
    APPT,
    BOOKING_REF,
    CUSTOMER,
    ENTRY,
    KEY,
    LINE_ID,
    MOVED_FROM,
    CommitServer,
    go_confirmation,
    make_commit_backend,
)
from tests.unit.test_backend_http_writes import (
    ALICE,
    BIZ,
    HOLD,
    LOC,
    NEW_START,
    NEW_START_UTC,
    STAFF_MARCUS,
    SVC,
    WINDOW_FROM,
    WINDOW_UNTIL,
    _go_waitlist_hold,
)

# --- Go's real waitlist entry (waitlist.go:955-985, newWaitlistEntryResponse) ---------------------

GO_WAITLIST_ENTRY: dict[str, Any] = {
    "id": ENTRY,
    "business_id": BIZ,
    "location_id": LOC,
    "customer_id": CUSTOMER,
    "services": [{"service_id": SVC, "staff_id": STAFF_MARCUS}],
    "date": "2026-07-17",
    "timeslots": [{"from": "09:00", "to": "12:00"}, {"from": "14:00", "to": "16:30"}],
    "status": 1,
    "created_at": "2026-07-10T01:02:03Z",
}


def go_waitlist_confirm(**entry_overrides: Any) -> dict[str, Any]:
    """Go's ``HoldConfirmation`` for a join_waitlist (201): ``waitlist_entry``, no ``appointment``."""
    return {
        "hold_id": HOLD,
        "action": "join_waitlist",
        "business": {"id": BIZ, "name": "QuickClips Express"},
        "location": {"id": LOC, "timezone": "Australia/Brisbane"},
        "waitlist_entry": {**GO_WAITLIST_ENTRY, **entry_overrides},
    }


def _appointment(**overrides: Any) -> dict[str, Any]:
    appointment: dict[str, Any] = dict(go_confirmation()["appointment"])
    appointment.pop("rescheduled_from_id")
    appointment.pop("a_field_go_may_add_later")
    appointment.update(overrides)
    return appointment


def go_cancel_confirm() -> dict[str, Any]:
    """A cancel confirm (200): ``appointment`` is the CANCELLED one (status 5)."""
    return go_confirmation(action="cancel", appointment=_appointment(status=5))


def go_reschedule_confirm() -> dict[str, Any]:
    """A reschedule confirm (201): the REPLACEMENT, carrying ``rescheduled_from_id`` (an
    appointment id, not a reference)."""
    return go_confirmation(
        action="reschedule",
        appointment=_appointment(
            id="aaaaaaaa-aaaa-4aaa-8aaa-aaaaaaaaaaa2",
            start_at=NEW_START_UTC,
            end_at="2026-07-24T02:30:00Z",
            rescheduled_from_id=MOVED_FROM,
        ),
    )


# --- #156 item 3: WaitlistStatus mirrors Go's int-enum (waitlist.go:19-32) ------------------------


def test_waitlist_status_mirrors_gos_four_values_exactly() -> None:
    assert {m.name: m.value for m in WaitlistStatus} == {
        "WAITING": 1,
        "EXPIRED": 2,
        "LEFT": 3,
        "BOOKED": 4,
    }


@pytest.mark.parametrize(
    ("wire", "expected"),
    [
        (1, WaitlistStatus.WAITING),
        (2, WaitlistStatus.EXPIRED),
        (3, WaitlistStatus.LEFT),
        (4, WaitlistStatus.BOOKED),
    ],
)
async def test_each_of_gos_waitlist_statuses_is_read_as_that_status(
    wire: int, expected: WaitlistStatus
) -> None:
    server = CommitServer([(201, go_waitlist_confirm(status=wire))])

    entry = await make_commit_backend(server).confirm_hold(ALICE, HOLD, KEY)

    assert isinstance(entry, WaitlistEntry) and entry.status is expected


async def test_a_status_go_does_not_define_is_an_unknown_outcome_not_a_guess() -> None:
    # 5 was this side's old CANCELLED (schema.dbml's stale comment); Go has no such status.
    server = CommitServer([(201, go_waitlist_confirm(status=5))])

    with pytest.raises(CommitOutcomeUnknown):
        await make_commit_backend(server).confirm_hold(ALICE, HOLD, KEY)


# --- #156 item 1: Go's real waitlist_entry shape --------------------------------------------------


async def test_gos_real_waitlist_entry_is_read_over_the_whole_ask() -> None:
    server = CommitServer([(201, go_waitlist_confirm())])

    entry = await make_commit_backend(server).confirm_hold(ALICE, HOLD, KEY)

    assert isinstance(entry, WaitlistEntry)
    assert entry.waitlist_entry_id == ENTRY and entry.business_id == BIZ
    assert entry.timezone == "Australia/Brisbane"
    # Two windows on the one local date: the ask runs from the earliest start to the latest end.
    assert entry.preferred_from.isoformat() == "2026-07-17T09:00:00+10:00"
    assert entry.preferred_until.isoformat() == "2026-07-17T16:30:00+10:00"
    assert entry.status is WaitlistStatus.WAITING
    # INV-003 positive control: the customer and the service ids ride Go's body and stay out.
    assert CUSTOMER in json.dumps(go_waitlist_confirm())
    serialised = json.dumps(entry.model_dump(mode="json"))
    assert CUSTOMER not in serialised and SVC not in serialised and STAFF_MARCUS not in serialised


async def test_a_waitlist_confirm_reads_the_same_whatever_the_key_order() -> None:
    """Go replays the stored JSON text byte for byte (Reconciliation §4): key order is Go's, not
    ours to rely on."""
    body = go_waitlist_confirm()
    reordered = {k: body[k] for k in reversed(list(body))}
    reordered["waitlist_entry"] = {k: GO_WAITLIST_ENTRY[k] for k in reversed(GO_WAITLIST_ENTRY)}

    first = await make_commit_backend(CommitServer([(201, body)])).confirm_hold(ALICE, HOLD, KEY)
    second = await make_commit_backend(CommitServer([(201, reordered)])).confirm_hold(
        ALICE, HOLD, KEY
    )

    assert first == second


async def test_a_replayed_waitlist_confirm_is_the_same_entry() -> None:
    server = CommitServer([(201, go_waitlist_confirm())])
    backend = make_commit_backend(server)

    assert await backend.confirm_hold(ALICE, HOLD, KEY) == await backend.confirm_hold(
        ALICE, HOLD, KEY
    )


# --- #156 item 2: the entry's service name comes from the hold the caller confirmed ---------------


async def _join_waitlist_and_say_yes() -> tuple[CommitServer, Any]:
    server = CommitServer(
        [(201, go_waitlist_confirm())],
        hold=_go_waitlist_hold(),
    )
    backend = make_commit_backend(server)
    config = {
        "configurable": {
            PRINCIPAL_CONFIG_KEY: ALICE,
            "thread_id": "alice:waitlist-service",
            LOCATION_CONFIG_KEY: (-27.4698, 153.0251),
        }
    }
    handles = await get_handle_store().substitute(
        conversation_id_of(config), {"business_id": BIZ, "location_id": LOC}
    )
    call = {
        "name": "hold_join_waitlist",
        "args": {
            "business_id": handles["business_id"],
            "service": "Men's Haircut",
            "preferred_from": WINDOW_FROM.isoformat(),
            "preferred_until": WINDOW_UNTIL.isoformat(),
            "location_id": handles["location_id"],
        },
        "id": "call_wl_1",
        "type": "tool_call",
    }
    responses = [AIMessage(content="", tool_calls=[call])]

    class Model:
        async def ainvoke(self, messages: Any, config: Any = None, **kwargs: Any) -> AIMessage:
            return responses.pop(0) if responses else AIMessage(content="Done.")

    graph = build_graph(
        backend, checkpointer=InMemorySaver(), model_factory=lambda t, tools: Model()
    )
    # The caller names the service: a join from history alone is confirmed first (G-D32).
    asked = [HumanMessage(content="Put me on the waitlist for a men's haircut")]
    paused = await graph.ainvoke({"messages": asked, "pending_confirmation": None}, config=config)
    assert "__interrupt__" in paused
    resumed = await graph.ainvoke(Command(resume={"confirmed": True}), config=config)
    assert "__interrupt__" not in resumed
    reply = next(
        m for m in resumed["messages"] if isinstance(m, ToolMessage) and m.name == "confirm_hold"
    )
    return server, reply


async def test_a_committed_waitlist_entry_names_the_service_the_caller_confirmed() -> None:
    server, reply = await _join_waitlist_and_say_yes()

    assert len(server.confirm_requests) == 1  # a count: the commit really ran, once
    assert reply.artifact["service"] == "Men's Haircut"
    assert "Men's Haircut" in str(reply.content)
    assert "Added to the waitlist" in str(reply.content)
    # Go's body carried no name (ids only): the name came from the hold, not from the entry.
    assert "service_name" not in json.dumps(GO_WAITLIST_ENTRY)


async def test_control_a_parse_of_go_alone_has_no_service_name_to_give() -> None:
    entry = await make_commit_backend(CommitServer([(201, go_waitlist_confirm())])).confirm_hold(
        ALICE, HOLD, KEY
    )

    assert isinstance(entry, WaitlistEntry) and entry.service == ""


# --- #156 item 6: confirm statuses and bodies -----------------------------------------------------


async def test_a_cancel_confirm_200_is_the_cancelled_appointment() -> None:
    server = CommitServer([(200, go_cancel_confirm())])

    booking = await make_commit_backend(server).confirm_hold(ALICE, HOLD, KEY)

    assert isinstance(booking, Booking)
    assert booking.status is BookingStatus.CANCELLED
    assert booking.booking_ref == BOOKING_REF and booking.appointment_id == APPT
    assert booking.rescheduled_from_ref is None


async def test_a_reschedule_confirm_201_is_the_replacement_and_its_origin_is_never_a_reference() -> (
    None
):
    server = CommitServer([(201, go_reschedule_confirm())])

    booking = await make_commit_backend(server).confirm_hold(ALICE, HOLD, KEY)

    assert isinstance(booking, Booking)
    assert booking.status is BookingStatus.CONFIRMED
    assert booking.start_at == NEW_START
    # rescheduled_from_id is an APPOINTMENT id: it is never put where a reference goes.
    assert booking.rescheduled_from_ref is None
    assert MOVED_FROM not in json.dumps(booking.model_dump(mode="json")) + repr(booking)
    # Positive control: Go's body does carry that id, so the absence above is the parse's doing.
    assert go_reschedule_confirm()["appointment"]["rescheduled_from_id"] == MOVED_FROM


def _told(action: str, booking: Booking) -> str:
    return _committed_content(action, booking.model_dump(mode="json"))


async def test_the_committed_text_says_cancelled_for_a_cancel_confirm() -> None:
    booking = await make_commit_backend(CommitServer([(200, go_cancel_confirm())])).confirm_hold(
        ALICE, HOLD, KEY
    )
    assert isinstance(booking, Booking)

    text = _told("cancel", booking)

    assert text.startswith("Cancelled: Men's Haircut with Marcus at QuickClips Express")
    assert "it has been cancelled" in text
    assert "Booked and confirmed" not in text and "Moved" not in text
    assert BOOKING_REF not in text and APPT not in text


async def test_the_committed_text_says_moved_for_a_reschedule_confirm() -> None:
    booking = await make_commit_backend(
        CommitServer([(201, go_reschedule_confirm())])
    ).confirm_hold(ALICE, HOLD, KEY)
    assert isinstance(booking, Booking)

    text = _told("reschedule", booking)

    assert text.startswith("Moved and confirmed: Men's Haircut with Marcus at QuickClips Express")
    assert "twenty-fourth" in text and "seventeenth" not in text  # the NEW day, location's zone
    assert "it has been moved" in text
    assert "Cancelled" not in text and MOVED_FROM not in text and BOOKING_REF not in text


async def test_a_confirm_reads_the_same_whatever_the_key_order() -> None:
    """§4: a replay is the stored JSON text, whose key order is not a fresh serialisation's."""
    for body in (go_cancel_confirm(), go_reschedule_confirm(), go_confirmation()):
        reordered = {k: body[k] for k in reversed(list(body))}
        reordered["appointment"] = {
            k: body["appointment"][k] for k in reversed(body["appointment"])
        }
        first = await make_commit_backend(CommitServer([(201, body)])).confirm_hold(
            ALICE, HOLD, KEY
        )
        second = await make_commit_backend(CommitServer([(201, reordered)])).confirm_hold(
            ALICE, HOLD, KEY
        )
        assert first == second
    assert LINE_ID in json.dumps(go_confirmation())  # control: the nested lines are in play
