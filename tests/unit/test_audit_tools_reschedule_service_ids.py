"""Audit: a reschedule checks the booking's OWN services, by id, never by a name looked up again.

A booking's ``service`` is every line's name joined with " + " (``_parse_booking_row``), and the
reschedule's schedule check resolved that text against the business's menu by exact name
(``_resolve_service_id``). So a two-service booking ("Men's Haircut + Beard Trim") and a booking
whose service has since been renamed were refused as "that business does not offer ..." before
anything was asked: they could never be moved by voice.

Go's schedule check takes ``service_ids`` (``squoot_be/internal/booking`` ``ScheduleCheckRequest``),
and Go's reschedule holds each line by its own ``ServiceID``, so the row's ids are the truth.
"""

from __future__ import annotations

import json
from typing import Any

import pytest

from concierge.tools import capabilities
from concierge.tools.backend import BackendError
from concierge.tools.backend_http import SCHEDULE_CHECK_PATH
from concierge.tools.conflicts import ScheduleCheckFailed
from tests.unit.test_backend_http_writes import (
    ALICE,
    APPT_MOVED,
    BIZ,
    BOOKING_REF,
    LOC,
    NEW_START,
    OLD_START_UTC,
    SVC,
    Server,
    _go_reschedule_hold,
    make_backend,
)

SVC_BEARD = "66666666-6666-4666-8666-666666666666"


def _row(*lines: tuple[str, str]) -> dict[str, Any]:
    """The caller's booking as ``GET /v1/me/appointments`` sends it, one entry per service line."""
    return {
        "id": APPT_MOVED,
        "booking_ref": BOOKING_REF,
        "status": 2,
        "start_at": OLD_START_UTC,
        "end_at": "2026-07-17T03:00:00Z",
        "business": {"id": BIZ, "name": "QuickClips Express"},
        "services": [
            {"service_id": sid, "name": name, "staff": {"id": "st1", "name": "Marcus"}}
            for sid, name in lines
        ],
        "location_id": LOC,
        "timezone": "Australia/Brisbane",
    }


def _checked_ids(server: Server) -> list[str]:
    (sent,) = [r for r in server.requests if r.url.path == SCHEDULE_CHECK_PATH]
    ids: list[str] = json.loads(sent.content)["service_ids"]
    return ids


async def _reschedule(server: Server) -> Any:
    return await capabilities.hold_reschedule_booking(
        ALICE, make_backend(server), BOOKING_REF, NEW_START
    )


async def test_a_two_service_booking_can_be_rescheduled() -> None:
    server = Server(
        appointments=[_row((SVC, "Men's Haircut"), (SVC_BEARD, "Beard Trim"))],
        hold=_go_reschedule_hold(),
    )

    await _reschedule(server)

    assert _checked_ids(server) == [SVC, SVC_BEARD]
    assert len(server.proposals) == 1


async def test_a_booking_whose_service_was_renamed_can_be_rescheduled() -> None:
    # The menu now calls SVC "Men's Haircut"; the booking was made when it was "Classic Cut".
    server = Server(appointments=[_row((SVC, "Classic Cut"))], hold=_go_reschedule_hold())

    await _reschedule(server)

    assert _checked_ids(server) == [SVC]
    assert len(server.proposals) == 1


async def test_control_a_single_service_booking_checks_the_same_id_it_always_did() -> None:
    server = Server(appointments=[_row((SVC, "Men's Haircut"))], hold=_go_reschedule_hold())

    await _reschedule(server)

    assert _checked_ids(server) == [SVC]
    assert len(server.proposals) == 1


async def test_control_a_new_booking_still_resolves_its_service_by_name() -> None:
    server = Server()

    with_the_name = await capabilities.hold_create_booking(
        ALICE, make_backend(server), BIZ, "Men's Haircut", "Marcus", NEW_START, LOC
    )
    assert with_the_name is not None
    assert _checked_ids(server) == [SVC]

    unknown = Server()
    try:
        await capabilities.hold_create_booking(
            ALICE, make_backend(unknown), BIZ, "Beard Trim", "Marcus", NEW_START, LOC
        )
    except BackendError as exc:
        assert "does not offer" in str(exc)
    else:
        raise AssertionError("a service off the menu must still be refused by name")
    assert unknown.writes == []


async def test_the_service_ids_never_reach_the_model() -> None:
    server = Server(appointments=[_row((SVC, "Men's Haircut"), (SVC_BEARD, "Beard Trim"))])

    (booking,) = await make_backend(server).my_bookings(ALICE)

    assert booking.service_ids == [SVC, SVC_BEARD]
    dumped = json.dumps(booking.model_dump(mode="json"))
    assert SVC not in dumped and SVC_BEARD not in dumped  # INV-003
    assert SVC not in repr(booking)


# --- a booking whose service has since gone from that location --------------------------------

# Go's `CheckSchedule` answers a service id the catalog no longer has, or one no longer active at
# that location, with `httperr.ErrValidation`: a 422 whose body carries no code, only these words.
GONE = [
    {"error": f"unknown service_id: {SVC}"},
    {"error": f"service is not offered: {SVC}"},
]


@pytest.mark.parametrize("body", GONE)
async def test_a_booking_whose_service_is_gone_is_refused_not_sent_round_to_try_again(
    body: dict[str, Any],
) -> None:
    server = Server(body, check_status=422, appointments=[_row((SVC, "Men's Haircut"))])

    with pytest.raises(BackendError) as raised:
        await _reschedule(server)

    said = str(raised.value)
    assert not isinstance(raised.value, ScheduleCheckFailed)
    assert "not offered" in said and "try again" not in said
    assert SVC not in said and "service_id" not in said  # INV-003, INV-007
    assert server.proposals == []


@pytest.mark.parametrize("body", GONE)
async def test_a_new_booking_for_a_service_gone_at_that_location_is_refused_the_same_way(
    body: dict[str, Any],
) -> None:
    server = Server(body, check_status=422)

    with pytest.raises(BackendError) as raised:
        await capabilities.hold_create_booking(
            ALICE, make_backend(server), BIZ, "Men's Haircut", "Marcus", NEW_START, LOC
        )

    assert not isinstance(raised.value, ScheduleCheckFailed)
    assert "not offered" in str(raised.value)
    assert server.proposals == []


async def test_control_any_other_422_from_the_check_is_still_unchecked() -> None:
    server = Server(
        {"error": "unknown location_id"}, check_status=422, appointments=[_row((SVC, "Cut"))]
    )

    with pytest.raises(ScheduleCheckFailed):
        await make_backend(server).check_schedule(
            ALICE,
            business_id=BIZ,
            location_id=LOC,
            service="Cut",
            start_at=NEW_START,
            service_ids=[SVC],
        )
