"""Go's FINAL ``booking-hold-commit`` build (squoot ``8008d849``, PR #1308): hold readbacks and
strict request bodies (#154).

Bodies are copied from Go's code: ``holdResponse`` / ``holdLineResponse`` (``holdhandler.go:53-108``),
``newCancelHold`` / the reschedule hold (``holdservice.go:209-289``), ``holdRequest``
(``holdhandler.go:34-51``) and Reconciliation 2026-10-07 §1-2, §5-6 of Go's specification.
"""

from __future__ import annotations

import json
import re
from datetime import UTC, datetime
from typing import Any

import pytest

from concierge.tools import capabilities
from concierge.tools.backend import BackendError
from concierge.tools.backend_http import _parse_hold
from tests.unit.test_backend_http_commit import (
    APPT,
    CommitServer,
    make_commit_backend,
)
from tests.unit.test_backend_http_writes import (
    ALICE,
    BIZ,
    HOLD,
    LOC,
    OLD_START,
    OLD_START_UTC,
    SVC,
    Server,
    _go_cancel_hold,
    _go_hold,
    _go_reschedule_hold,
    _go_waitlist_hold,
    _line,
    cancel_hold,
    make_backend,
    propose,
    reschedule_hold,
    waitlist_hold,
)

# --- #154 item 4: a reschedule hold reads back "from <previous> to <new>" -------------------------

# Go's reschedule hold (holdservice.go:275-289): top-level start/end are the NEW overall range,
# `previous` the appointment's CURRENT start and end. The old slot is 12:00-12:30 Friday, the new
# one is 15:00-15:45 the Friday after, so the two cannot be mistaken for each other.
NEW_END_UTC = "2026-07-24T05:45:00Z"
_NEW_LINE = {
    **_line(65.0, 1),
    "start_at": "2026-07-24T05:00:00Z",
    "end_at": NEW_END_UTC,
}
GO_RESCHEDULE_HOLD = _go_reschedule_hold(
    start_at="2026-07-24T05:00:00Z",
    end_at=NEW_END_UTC,
    lines=[_NEW_LINE],
)


def test_a_reschedule_hold_reads_back_from_the_current_time_to_the_new_one() -> None:
    hold = _parse_hold(GO_RESCHEDULE_HOLD)

    # "... from Friday the seventeenth at midday to Friday the twenty-fourth at three pm": the old
    # time is the one after `from`, the new one after `to`.
    from_part, to_part = hold.summary.split(" from ", 1)[1].split(" to ", 1)
    assert "seventeenth" in from_part and "twenty-fourth" not in from_part
    assert "twenty-fourth" in to_part and "seventeenth" not in to_part
    assert hold.previous_start_at == OLD_START
    assert hold.start_at == datetime(2026, 7, 24, 5, 0, tzinfo=UTC)


def test_a_reschedule_holds_end_is_the_new_end_not_the_previous_one() -> None:
    hold = _parse_hold(GO_RESCHEDULE_HOLD)

    assert hold.end_at == datetime(2026, 7, 24, 5, 45, tzinfo=UTC)  # FR-062's input
    assert hold.end_at != datetime(2026, 7, 17, 2, 30, tzinfo=UTC)  # not `previous.end_at`
    assert GO_RESCHEDULE_HOLD["previous"]["end_at"] == "2026-07-17T02:30:00Z"  # control


async def test_a_reschedule_over_the_wire_carries_the_new_end_into_the_hold() -> None:
    server = Server(hold=GO_RESCHEDULE_HOLD)

    hold = await reschedule_hold(make_backend(server))

    assert hold.end_at == datetime(2026, 7, 24, 5, 45, tzinfo=UTC)
    assert hold.previous_start_at == OLD_START and OLD_START_UTC in json.dumps(GO_RESCHEDULE_HOLD)


# --- #154 item 5: a cancel hold names no price --------------------------------------------------

# Go's cancel hold (holdservice.go:209-232): the line's price_type is 3 when the booked price is 0,
# else 1, and the top-level start/end are the appointment's CURRENT times.
_PRICE_WORDS = re.compile(r"\$|dollar|cent|zero|free|no charge|price|\d+\.\d\d", re.IGNORECASE)


def _go_cancel(price: float, price_type: int) -> dict[str, Any]:
    return _go_cancel_hold(
        start_at=OLD_START_UTC,
        end_at="2026-07-17T02:30:00Z",
        lines=[_line(price, price_type)],
    )


@pytest.mark.parametrize(("price", "price_type"), [(0.0, 3), (65.0, 1)])
def test_a_cancel_readback_states_no_price_whatever_the_line_says(
    price: float, price_type: int
) -> None:
    hold = _parse_hold(_go_cancel(price, price_type))

    assert hold.summary.startswith(
        "Shall I cancel your Men's Haircut with Marcus at QuickClips Express on "
    )
    assert not _PRICE_WORDS.search(hold.summary), hold.summary


def test_control_a_create_readback_does_state_the_price_and_a_free_one_says_so() -> None:
    fixed = _parse_hold(_go_hold()).summary
    free = _parse_hold(_go_hold(lines=[_line(0.0, 3)])).summary

    assert "sixty-five" in fixed and _PRICE_WORDS.search(fixed)
    assert "no charge" in free  # the detector would have caught a cancel that said as much


def test_a_cancel_hold_takes_its_time_from_previous_not_its_top_level_range() -> None:
    hold = _parse_hold(_go_cancel(65.0, 1))

    assert hold.previous_start_at == OLD_START
    # The top-level range of a cancel is the appointment's current time: it is not a slot the
    # caller is taking, so the hold carries none (the contract: absent for cancel).
    assert hold.start_at is None and hold.end_at is None
    assert "start_at" in _go_cancel(65.0, 1)  # control: Go does send it


# --- #154 item 8: strict decode (Reconciliation §1-2) ---------------------------------------------

# Go's request fields per action (holdhandler.go:34-51, hold spec FR-001..FR-003): anything else
# is 422 invalid_hold_request, and so is a null where a string is expected.
ALLOWED_KEYS = {
    "create": {"action", "business_id", "location_id", "service_id", "staff_id", "start_at"},
    "cancel": {"action", "appointment_id", "reason"},
    "reschedule": {"action", "appointment_id", "start_at"},
    "join_waitlist": {"action", "business_id", "location_id", "services", "date", "timeslots"},
}
HH_MM = re.compile(r"^([01]\d|2[0-3]):[0-5]\d$")


def _no_nulls(value: Any) -> bool:
    if value is None:
        return False
    if isinstance(value, dict):
        return all(_no_nulls(v) for v in value.values())
    if isinstance(value, list):
        return all(_no_nulls(v) for v in value)
    return True


async def _every_body() -> list[dict[str, Any]]:
    """One body per action, with every optional the client can send both present and absent."""
    server = Server(hold=_go_hold())
    backend = make_backend(server)
    await propose(backend)  # create, staff named
    await propose(backend, staff_name=None)  # create, nobody named
    server.hold = _go_cancel_hold()
    await cancel_hold(backend)
    await cancel_hold(backend, reason="plans changed")
    await cancel_hold(backend, reason="   ")
    server.hold = _go_reschedule_hold()
    await reschedule_hold(backend)
    server.hold = _go_waitlist_hold()
    await waitlist_hold(backend)
    await waitlist_hold(backend, staff_name="Marcus")
    return [json.loads(r.content) for r in server.proposals]


async def test_no_body_carries_a_field_its_action_does_not_take() -> None:
    bodies = await _every_body()

    assert {b["action"] for b in bodies} == set(ALLOWED_KEYS)  # every action was driven
    for body in bodies:
        assert set(body) <= ALLOWED_KEYS[body["action"]], body
    # Positive control: the check fails on a body with a stray field.
    stray = {"action": "cancel", "appointment_id": APPT, "business_id": BIZ}
    assert not set(stray) <= ALLOWED_KEYS["cancel"]


async def test_no_body_carries_a_null_anywhere() -> None:
    bodies = await _every_body()

    assert all(_no_nulls(b) for b in bodies), bodies
    assert not _no_nulls({"action": "create", "staff_id": None})  # control


async def test_a_waitlist_join_always_sends_the_location_even_when_none_was_named() -> None:
    server = Server(hold=_go_waitlist_hold())

    await waitlist_hold(make_backend(server), location_id=None)

    assert json.loads(server.proposals[0].content)["location_id"] == LOC


async def test_a_create_leaves_the_location_to_the_primary_only_by_sending_the_resolved_one() -> (
    None
):
    server = Server(hold=_go_hold())

    await propose(make_backend(server))

    assert json.loads(server.proposals[0].content)["location_id"] == LOC


@pytest.mark.parametrize(
    ("first", "last"),
    [
        (datetime(2026, 7, 17, 9, 0), datetime(2026, 7, 17, 12, 0)),
        (datetime(2026, 7, 17, 9, 5, 30, 123456), datetime(2026, 7, 17, 12, 45, 59)),
        (datetime(2026, 7, 17, 0, 0), datetime(2026, 7, 18, 0, 0)),  # a whole day
        (datetime(2026, 7, 17, 8, 0), datetime(2026, 7, 18, 0, 0)),  # to the next midnight
        (datetime(2026, 7, 17, 0, 0), datetime(2026, 7, 17, 23, 59, 59, 999999)),
    ],
)
async def test_a_waitlist_window_is_always_exactly_hh_mm_and_never_24_00(
    first: datetime, last: datetime
) -> None:
    server = Server(hold=_go_waitlist_hold())

    await waitlist_hold(make_backend(server), preferred_from=first, preferred_until=last)

    (slot,) = json.loads(server.proposals[0].content)["timeslots"]
    assert HH_MM.match(slot["from"]) and HH_MM.match(slot["to"]), slot
    assert slot["from"] < slot["to"] and slot["to"] != "24:00"
    assert not HH_MM.match("9:00") and not HH_MM.match("24:00")  # control: Go's refusals


async def test_a_waitlist_window_that_does_not_end_after_it_starts_is_refused_before_the_request() -> (
    None
):
    server = Server(hold=_go_waitlist_hold())

    with pytest.raises(BackendError):
        await waitlist_hold(
            make_backend(server),
            preferred_from=datetime(2026, 7, 17, 9, 0),
            preferred_until=datetime(2026, 7, 17, 9, 0),
        )

    assert server.proposals == []


async def test_a_waitlist_names_one_service_once_never_twice() -> None:
    server = Server(hold=_go_waitlist_hold())
    backend = make_backend(server)

    await waitlist_hold(backend)
    await waitlist_hold(backend, staff_name="Marcus")

    for request in server.proposals:
        ids = [s["service_id"] for s in json.loads(request.content)["services"]]
        assert ids == [SVC] and len(set(ids)) == len(ids)
    # Control: a body naming one service twice is what the uniqueness check would catch.
    assert len({SVC, SVC}) != len([SVC, SVC])


def test_the_idempotency_key_is_nonblank_utf8_and_far_under_255_for_any_thread() -> None:
    for thread in ("t", "alice:" + "é" * 5000, "x" * 100_000, ""):
        key = capabilities.idempotency_key(thread, HOLD)
        assert key.strip() and len(key) <= 255 and key.encode("utf-8").decode("utf-8") == key
        assert len(key) < 64
    # Control: the bound is a real one, not "never exceeded because nothing is long".
    assert len("sq-" + "a" * 256) > 255


async def test_the_key_that_rides_a_confirm_is_the_derived_one_under_the_bound() -> None:
    server = CommitServer()

    await capabilities.confirm_hold(ALICE, make_commit_backend(server), HOLD, "x" * 100_000)

    sent = server.confirm_requests[0].headers["Idempotency-Key"]
    assert sent == capabilities.idempotency_key("x" * 100_000, HOLD) and len(sent) <= 255
