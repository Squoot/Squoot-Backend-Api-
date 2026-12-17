"""W-12: every backend refusal maps to a fixed sentence (FR-028..031, INV-007) (#155).

TC-028, TC-029, TC-030, TC-031, TC-071, TC-085..TC-088, TC-090, TC-091. Stub/real parity (TC-051)
is in ``test_stub_write_parity.py``.

A propose-path row goes through the real ``create_hold`` and ``httpx.MockTransport``, returning the
status and code Go's refusal tables define. A commit-path row goes through the pure mapping
function ``_write_refusal`` AND (W-13) through the real ``confirm_hold`` over the same transport.
"""

from __future__ import annotations

import logging
import re
from datetime import timedelta
from typing import Any

import pytest

from concierge.tools.backend import (
    BackendError,
    CommitOutcomeUnknown,
    HoldExpired,
    PrepaymentRequired,
    SlotTaken,
)
from concierge.tools.backend_http import BackendStatusError, _write_refusal
from concierge.tools.contracts import HoldAction
from concierge.tools.refusals import REFUSALS, ROUTE_NOT_AVAILABLE
from tests.unit.test_backend_http_writes import (
    ALICE,
    APPT_PREV,
    BIZ,
    START,
    Server,
    make_backend,
    propose,
)

_TIME = "can't be booked online"
_ONLINE = "isn't taking online bookings"
_FUTURE_DAY = "needs a future day"
_BUG = "went wrong on our side"

# (status, code, outcome class, a phrase the fixed sentence must contain)
PROPOSE_ONLY: list[tuple[int, str, type[BackendError], str]] = [
    (409, "slot_unavailable", SlotTaken, "isn't free"),
    (422, "start_in_past", BackendError, _TIME),
    (422, "too_soon", BackendError, _TIME),
    (422, "beyond_booking_window", BackendError, _TIME),
    (422, "off_grid", BackendError, _TIME),
    (404, "business_not_bookable", BackendError, _ONLINE),
    (422, "location_not_bookable", BackendError, _ONLINE),
    (422, "service_not_bookable", BackendError, _ONLINE),
    (422, "staff_not_bookable", BackendError, _ONLINE),
    (422, "staff_not_offering_service", BackendError, _ONLINE),
    (422, "location_mismatch", BackendError, _ONLINE),
    (404, "booking_not_found", BackendError, "not one of their bookings"),
    (422, "date_in_past", BackendError, _FUTURE_DAY),
    (422, "invalid_timeslot", BackendError, _FUTURE_DAY),
    (409, "hold_limit_reached", BackendError, "too many changes are waiting for confirmation"),
]
BOTH_PATHS: list[tuple[int, str, type[BackendError], str]] = [
    (409, "booking_not_cancellable", BackendError, "can't be changed online"),
    (409, "inside_cancellation_window", BackendError, "too close to the time"),
    (422, "waitlist_disabled", BackendError, "doesn't keep a waitlist"),
    (422, "waitlist_window_too_soon", BackendError, "too soon for the waitlist"),
    (409, "already_waiting", BackendError, "already on that waitlist"),
    (422, "invalid_hold_request", BackendError, _BUG),
    (403, "profile_incomplete", BackendError, "finish their profile in the app"),
    (409, "client_time_conflict", BackendError, "overlaps another booking"),
]
COMMIT_ONLY: list[tuple[int, str, type[BackendError], str]] = [
    (409, "slot_taken", SlotTaken, "taken moments ago"),
    (409, "hold_stale", BackendError, "details changed since the proposal"),
    (410, "hold_expired", HoldExpired, "proposal lapsed"),
    (410, "hold_released", HoldExpired, "proposal lapsed"),
    (404, "hold_not_found", HoldExpired, "proposal lapsed"),
    (409, "hold_already_committed", CommitOutcomeUnknown, "outcome is unknown"),
    (422, "idempotency_key_required", BackendError, _BUG),
    (409, "idempotency_key_reused", BackendError, _BUG),
    (409, "prepayment_required", PrepaymentRequired, "paid for up front"),
    (409, "cancellation_fee_required", BackendError, "carries a late fee"),
]
BUG_CLASS = ["invalid_hold_request", "idempotency_key_required", "idempotency_key_reused"]

PROPOSE_ROWS = PROPOSE_ONLY + BOTH_PATHS
COMMIT_ROWS = BOTH_PATHS + COMMIT_ONLY


def go_refusal(code: str, error: str = "refused") -> dict[str, str]:
    """Go's error body: ``{"error": <text>, "code": <code>}``."""
    return {"error": error, "code": code}


async def refused_on_propose(status: int, body: Any, **kwargs: Any) -> BackendError:
    server = Server(hold=body, hold_status=status)
    with pytest.raises(BackendError) as caught:
        await propose(make_backend(server), **kwargs)
    return caught.value


def commit_refusal(status: int, code: str) -> BackendError:
    return _write_refusal(BackendStatusError(status, "text", code=code), route="commit")


def test_the_rows_cover_every_code_the_table_defines() -> None:
    covered = {code for _s, code, _c, _p in PROPOSE_ROWS + COMMIT_ROWS}
    assert covered == set(REFUSALS)


@pytest.mark.parametrize(("status", "code", "outcome", "phrase"), PROPOSE_ROWS)
async def test_tc028_a_refusal_at_propose_maps_to_its_class_and_fixed_sentence(
    status: int, code: str, outcome: type[BackendError], phrase: str
) -> None:
    exc = await refused_on_propose(status, go_refusal(code))

    assert type(exc) is outcome
    assert exc.code == code
    assert str(exc) == REFUSALS[code][1]
    assert phrase in str(exc)


@pytest.mark.parametrize(("status", "code", "outcome", "phrase"), COMMIT_ROWS)
def test_tc028_a_refusal_at_commit_maps_to_its_class_and_fixed_sentence(
    status: int, code: str, outcome: type[BackendError], phrase: str
) -> None:
    exc = commit_refusal(status, code)

    assert type(exc) is outcome
    assert exc.code == code
    assert str(exc) == REFUSALS[code][1]
    assert phrase in str(exc)


@pytest.mark.parametrize(("status", "code", "outcome", "phrase"), COMMIT_ROWS)
async def test_tc028_a_refusal_at_commit_over_the_real_client_maps_the_same_way(
    status: int, code: str, outcome: type[BackendError], phrase: str
) -> None:
    from tests.unit.test_backend_http_commit import HOLD, CommitServer, make_commit_backend

    server = CommitServer([(status, go_refusal(code, "go text for Alice at 1 Brunswick St"))])
    with pytest.raises(BackendError) as caught:
        await make_commit_backend(server).confirm_hold(ALICE, HOLD, "sq-key")

    assert type(caught.value) is outcome
    assert caught.value.code == code
    assert str(caught.value) == REFUSALS[code][1]
    assert phrase in str(caught.value)
    assert "Brunswick" not in str(caught.value)  # the backend's own text never reaches the model
    assert len(server.confirm_requests) == 1  # a refusal is an answer: no retry


def test_tc028_control_the_comparison_sees_a_sentence_that_differs() -> None:
    assert str(commit_refusal(409, "slot_taken")) != str(commit_refusal(409, "hold_stale"))
    assert type(commit_refusal(409, "slot_taken")) is not type(commit_refusal(409, "hold_stale"))


@pytest.mark.parametrize("code", BUG_CLASS)
async def test_tc028_a_bug_class_code_is_logged_at_error_without_the_backends_text(
    code: str, caplog: pytest.LogCaptureFixture
) -> None:
    with caplog.at_level(logging.DEBUG, logger="concierge.tools.backend_http"):
        await refused_on_propose(422, go_refusal(code, "secret detail service_id=abc"))
        commit_refusal(409, code)

    errors = [r for r in caplog.records if r.levelno == logging.ERROR]
    assert len(errors) == 2
    assert all(code in r.getMessage() for r in errors)
    assert "secret detail" not in caplog.text and "service_id" not in caplog.text


async def test_tc028_control_an_ordinary_refusal_is_not_logged_at_error(
    caplog: pytest.LogCaptureFixture,
) -> None:
    with caplog.at_level(logging.DEBUG, logger="concierge.tools.backend_http"):
        await refused_on_propose(409, go_refusal("slot_unavailable"))
        commit_refusal(409, "slot_taken")

    assert not [r for r in caplog.records if r.levelno >= logging.ERROR]


async def test_tc028_the_cancel_reschedule_and_waitlist_actions_map_the_same_way() -> None:
    server = Server(hold=go_refusal("booking_not_found"), hold_status=404)
    backend = make_backend(server)
    for action in (HoldAction.CANCEL, HoldAction.RESCHEDULE):
        with pytest.raises(BackendError) as caught:
            await backend.create_hold(
                ALICE, action, appointment_id=APPT_PREV, business_id=BIZ, start_at=START
            )
        assert caught.value.code == "booking_not_found"
        assert str(caught.value) == REFUSALS["booking_not_found"][1]

    waitlist = Server(hold=go_refusal("waitlist_disabled"), hold_status=422)
    with pytest.raises(BackendError) as caught:
        await make_backend(waitlist).create_hold(
            ALICE,
            HoldAction.JOIN_WAITLIST,
            business_id=BIZ,
            service="Men's Haircut",
            preferred_from=START,
            preferred_until=START + timedelta(hours=2),
        )
    assert caught.value.code == "waitlist_disabled"
    assert str(caught.value) == REFUSALS["waitlist_disabled"][1]


async def test_tc029_an_unrecognised_code_is_the_generic_nothing_changed_sentence() -> None:
    exc = await refused_on_propose(409, go_refusal("a_code_go_adds_later"))

    assert type(exc) is BackendError
    assert exc.code == "a_code_go_adds_later"
    assert str(exc) == "the booking system refused; nothing changed"


async def test_tc029_a_refusal_with_no_code_that_is_not_a_missing_route_is_generic() -> None:
    exc = await refused_on_propose(409, {"error": "no code here"})

    assert type(exc) is BackendError
    assert str(exc) == "the booking system refused; nothing changed"


def test_tc029_control_a_known_code_is_not_generic() -> None:
    assert str(commit_refusal(409, "slot_taken")) != ("the booking system refused; nothing changed")


async def test_tc030_the_proposal_route_not_found_with_no_code_says_changes_are_not_available() -> (
    None
):
    server = Server(hold={"error": "not found"}, hold_status=404)
    with pytest.raises(BackendError) as caught:
        await propose(make_backend(server))

    assert str(caught.value) == ROUTE_NOT_AVAILABLE
    assert "aren't available yet" in str(caught.value)
    assert caught.value.code == "route_not_available"


async def test_tc030_control_a_404_that_carries_a_code_is_not_a_missing_route() -> None:
    exc = await refused_on_propose(404, go_refusal("business_not_bookable"))

    assert "aren't available yet" not in str(exc)
    assert exc.code == "business_not_bookable"


async def test_tc031_an_incomplete_profile_says_to_finish_it_in_the_app_and_nothing_was_booked() -> (
    None
):
    exc = await refused_on_propose(403, go_refusal("profile_incomplete"))

    assert "finish their profile in the app" in str(exc)
    assert "nothing was booked" in str(exc)
    assert exc.code == "profile_incomplete"


async def test_tc031_control_a_403_with_no_code_is_not_the_profile_sentence() -> None:
    exc = await refused_on_propose(403, {"error": "forbidden"})

    assert "profile" not in str(exc)


async def test_tc071_the_backends_error_text_never_reaches_the_model() -> None:
    leaky = (
        "service_id=33333333-3333-4333-8333-333333333333 staff_id="
        "99999999-9999-4999-8999-999999999991 not sellable at 22222222-2222-4222-8222-222222222222"
    )
    pattern = re.compile(r"service_id=|staff_id=|[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-")
    messages = []
    for status, code, *_ in PROPOSE_ROWS:
        exc = await refused_on_propose(status, go_refusal(code, leaky))
        messages.append(str(exc))
        assert exc.__cause__ is not None
    messages.append(str(await refused_on_propose(409, go_refusal("unlisted_code", leaky))))
    messages.append(str(await refused_on_propose(404, {"error": leaky})))
    messages.append(str(commit_refusal(409, "slot_taken")))

    assert len(messages) > len(PROPOSE_ROWS)
    for text in messages:
        assert not pattern.search(text), text
        assert "not sellable" not in text


def test_tc071_control_the_detector_catches_text_that_carries_ids() -> None:
    pattern = re.compile(r"service_id=|staff_id=|[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-")
    assert pattern.search("refused: service_id=33333333-3333-4333-8333-333333333333")
    assert pattern.search("staff_id=x")


async def test_tc085_inside_the_cancellation_window_says_too_close_and_nothing_changed() -> None:
    exc = await refused_on_propose(409, go_refusal("inside_cancellation_window"))

    assert "too close to the time to change online" in str(exc)
    assert "nothing changed" in str(exc)


@pytest.mark.parametrize("code", ["waitlist_disabled", "waitlist_window_too_soon"])
async def test_tc086_waitlist_refusals_map_to_their_own_sentence_at_propose_and_commit(
    code: str,
) -> None:
    at_propose = await refused_on_propose(422, go_refusal(code))
    at_commit = commit_refusal(422, code)

    assert str(at_propose) == str(at_commit) == REFUSALS[code][1]
    other = "waitlist_window_too_soon" if code == "waitlist_disabled" else "waitlist_disabled"
    assert str(at_propose) != REFUSALS[other][1]


async def test_tc087_the_hold_limit_says_finish_or_drop_one_and_nothing_is_committed() -> None:
    server = Server(hold=go_refusal("hold_limit_reached"), hold_status=409)
    with pytest.raises(BackendError) as caught:
        await propose(make_backend(server))

    assert "too many changes are waiting for confirmation" in str(caught.value)
    assert "finish or drop one" in str(caught.value)
    assert [r.method for r in server.writes] == ["POST"]  # the proposal alone; no confirm


@pytest.mark.parametrize(
    ("status", "code"),
    [(404, "business_not_bookable"), (422, "service_not_bookable"), (422, "staff_not_bookable")],
)
async def test_tc088_a_not_bookable_refusal_says_the_business_is_not_taking_online_bookings(
    status: int, code: str
) -> None:
    exc = await refused_on_propose(status, go_refusal(code))

    assert "isn't taking online bookings" in str(exc)


async def test_tc090_a_profile_incomplete_refusal_is_the_fr031_sentence() -> None:
    exc = await refused_on_propose(403, go_refusal("profile_incomplete"))

    assert str(exc) == REFUSALS["profile_incomplete"][1]
    assert str(commit_refusal(403, "profile_incomplete")) == str(exc)


async def test_tc091_the_proposal_route_not_found_makes_exactly_one_request_and_no_retry() -> None:
    server = Server(hold={"error": "404 page not found"}, hold_status=404)
    with pytest.raises(BackendError) as caught:
        await propose(make_backend(server))

    assert str(caught.value) == ROUTE_NOT_AVAILABLE
    assert len(server.proposals) == 1


async def test_tc091_control_a_served_route_is_requested_once_and_answers() -> None:
    server = Server()
    await propose(make_backend(server))

    assert len(server.proposals) == 1


# --- hold_stale narrowed (Go Reconciliation 2026-10-07 §5, #155) ---------------------------------


def test_the_stale_sentence_is_true_for_a_create_and_for_a_reschedule() -> None:
    """A catalogue reprice no longer stales a reschedule (its lines keep the price they were booked
    at), so "the price changed" would be false there. The sentence names no cause that only one
    action can have, and still tells the model to propose again."""
    # What the commit path really raises, not just the table row.
    text = str(commit_refusal(409, "hold_stale")).lower()

    assert "price" not in text
    assert "changed since the proposal" in text and "propose it again" in text
    assert "nothing changed" in text
    assert text == str(REFUSALS["hold_stale"][1]).lower()
    # Positive control: the old sentence is what the check rejects.
    assert "price" in "the price or details changed since the proposal"
