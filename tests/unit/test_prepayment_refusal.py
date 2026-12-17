"""A commit Go refuses at confirm, through the real ``HttpBackend`` and the real graph (call e1f78839).

Dev call e1f78839 (2026-11-27): the caller said yes to a prepaid service. Go's
``POST /v1/me/booking-holds/{id}/confirm`` answered 409 ``prepayment_required``; the concierge
released the hold, was told only "the booking system refused; nothing changed", said "That one
couldn't be held", and then held another time of the same service at the same venue — which Go
refuses the same way.

The bodies here are built the way Go writes them (``httpx.WriteError``: ``json.NewEncoder`` of
``{"error", "code"}``, compact, newline-terminated) with the messages Go's handlers use on
``origin/main``. They are not captured bytes, so they live here and not in
``tests/fixtures/go_booking_holds/`` (whose bodies must be Go's own).
"""

from __future__ import annotations

import json
from typing import Any

import httpx
import pytest

from concierge.tools import capabilities
from concierge.tools.backend import BackendError, PrepaymentRequired
from concierge.tools.refusals import REFUSALS, refusal
from tests.unit.test_go_contract_fixtures import (
    ALICE,
    APPOINTMENT,
    CREATE_CALL,
    GO_HOLD_ID,
    KEY,
    GoServer,
    leaks_go_text,
    make_backend,
    reply_of,
    run_graph,
)

GENERIC = str(refusal("a_code_nobody_defined"))

# squoot_be/internal/booking/holdconfirm.go (planCreateWrite) on origin/main.
PREPAYMENT_TEXT = "this booking needs a prepayment, which can be paid in the app"
# client_time.go: overlapMessage(...) + " (appointment <id>, <role>)".
CLASH_TEXT = (
    "This time overlaps your Women's Cut & Blow-Dry at Bloom Hair Studio, 10:00–11:00. "
    f"(appointment {APPOINTMENT}, own)"
)
# cancellationterms.go: errFeeRequired.
FEE_TEXT = "a late cancellation or reschedule costs 25.00 AUD; accept the fee to go ahead"


def go_error(status: int, message: str, code: str) -> httpx.Response:
    """A refusal exactly as Go's ``WriteError`` encodes it."""
    body = json.dumps({"error": message, "code": code}, separators=(",", ":"), ensure_ascii=False)
    return httpx.Response(
        status,
        headers={"Content-Type": "application/json; charset=utf-8"},
        content=(body + "\n").encode("utf-8"),
    )


class ConfirmRefusingServer(GoServer):
    """Go, with the confirm answered by an inline refusal instead of a captured fixture."""

    def __init__(self, confirm_response: httpx.Response, **kwargs: Any) -> None:
        super().__init__(**kwargs)
        self.confirm_response = confirm_response

    def __call__(self, request: httpx.Request) -> httpx.Response:
        if request.method == "POST" and request.url.path.endswith("/confirm"):
            self.requests.append(request)
            return self.confirm_response
        return super().__call__(request)


async def commit_refused(response: httpx.Response) -> BackendError:
    backend = make_backend(ConfirmRefusingServer(response))
    with pytest.raises(BackendError) as raised:
        await backend.confirm_hold(ALICE, GO_HOLD_ID, KEY)
    return raised.value


# --- the real client: Go's 409 -> a fixed sentence -------------------------------------------------


async def test_prepayment_required_on_confirm_is_its_own_sentence_not_the_generic_one() -> None:
    """Since the in-app checkout (concierge-prepaid-checkout) the refusal keeps the hold open for
    the card: its own exception, never the generic sentence, never a re-proposal."""
    exc = await commit_refused(go_error(409, PREPAYMENT_TEXT, "prepayment_required"))

    assert isinstance(exc, PrepaymentRequired)
    assert exc.code == "prepayment_required"
    said = str(exc)
    assert said != GENERIC
    assert "paid for up front" in said
    assert "not booked" in said
    assert "don't propose it again" in said  # no re-proposal loop (call e1f78839)
    assert not leaks_go_text(said, PREPAYMENT_TEXT)  # INV-007


async def test_a_clash_with_the_callers_own_booking_on_confirm_is_named_without_its_id() -> None:
    exc = await commit_refused(go_error(409, CLASH_TEXT, "client_time_conflict"))

    assert exc.code == "client_time_conflict"
    said = str(exc)
    assert said != GENERIC
    assert "overlaps another booking" in said and "my_bookings" in said
    assert APPOINTMENT not in said  # INV-003: Go's text names the appointment's id
    assert not leaks_go_text(said, CLASH_TEXT)


async def test_a_late_fee_on_confirm_is_named_and_never_sent_back_for_another_proposal() -> None:
    exc = await commit_refused(go_error(409, FEE_TEXT, "cancellation_fee_required"))

    assert exc.code == "cancellation_fee_required"
    said = str(exc)
    assert said != GENERIC
    assert "late fee" in said and "in the app" in said and "nothing changed" in said
    # A re-proposal would confirm a fee the caller never heard: the sentence must not invite one.
    assert "propose it again" not in said
    assert "25.00" not in said


@pytest.mark.parametrize(
    ("code", "message"),
    [
        ("slot_taken", "that time is no longer bookable"),
        ("hold_stale", "the business, service or price changed since this hold was made"),
    ],
)
async def test_the_other_confirm_conflicts_keep_their_own_accurate_sentence(
    code: str, message: str
) -> None:
    exc = await commit_refused(go_error(409, message, code))

    assert exc.code == code
    assert str(exc) == REFUSALS[code][1] != GENERIC
    assert not leaks_go_text(str(exc), message)


# --- the real graph: what the model is told after the caller's yes ---------------------------------


# A prepaid service refused at confirm, through the graph over the real client, is
# test_prepaid_gate.py::test_tc039_and_tc006_the_refusal_over_the_real_client_requotes_once_and_never_confirms_twice:
# the hold stays open for the card, the confirm is never sent twice, nothing is released.


async def test_a_commit_refusal_says_the_proposal_went_through_and_the_last_step_refused() -> None:
    """The hold existed: "couldn't be held" is false. The model is told which step refused."""
    server = ConfirmRefusingServer(
        go_error(409, "something Go adds later", "a_code_go_adds_later"),
        propose="create_hold_create",
        release="delete_204",
    )

    _, messages = await run_graph("prepayment:generic", server, CREATE_CALL)

    reply = str(reply_of(messages).content)
    assert reply.startswith("Nothing was booked.")
    assert "The proposal itself went through" in reply
    assert "refused it at the final step" in reply
    assert GENERIC in reply  # the reason, as the table gives it
    assert "something Go adds later" not in reply


async def test_the_refused_commit_step_names_go_s_code(monkeypatch: pytest.MonkeyPatch) -> None:
    """The call-flow line for a refused commit says WHY (it said only ``reason=refused``)."""
    steps: list[tuple[str, dict[str, Any]]] = []
    monkeypatch.setattr(
        capabilities, "call_flow_event", lambda event, **fields: steps.append((event, fields))
    )
    backend = make_backend(
        ConfirmRefusingServer(go_error(409, PREPAYMENT_TEXT, "prepayment_required"))
    )

    with pytest.raises(BackendError):
        await capabilities.confirm_hold(ALICE, backend, GO_HOLD_ID, "thread-1")

    assert steps == [
        (
            "hold_commit_refused",
            {"hold_id": GO_HOLD_ID, "reason": "refused", "code": "prepayment_required"},
        )
    ]
