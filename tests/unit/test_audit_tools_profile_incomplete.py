"""Audit: an Incomplete account's ``403 profile_incomplete`` reaches the caller as FR-031's sentence.

Go's ``Authenticate`` (``squoot_be/internal/platform/httpx/auth.go``) refuses every route off its
allow-list for an Incomplete account with ``httperr.ErrProfileIncomplete``: a 403 whose body is
``{"error": "profile completion required", "code": "profile_incomplete"}``. The marketplace profile
and its service staff list are ``OptionalAuthenticate`` and ``GET /auth/me`` is allow-listed, so those
three still answer.

Two paths dropped the code. A READ ignored it, so ``my_bookings`` said the request was "not
available". And the schedule check, which runs before every create or reschedule proposal, wrapped
the refusal as "could not be checked, try again", so the caller was sent round a loop that never
ends instead of being told to finish their profile.
"""

from __future__ import annotations

import json
from typing import Any

import httpx
import pytest

from concierge.tools import build_tools, capabilities
from concierge.tools.backend import BackendError
from concierge.tools.backend_http import (
    CALLER_PROFILE_PATH,
    HOLDS_PATH,
    MY_APPOINTMENTS_PATH,
    SCHEDULE_CHECK_PATH,
    HttpBackend,
    HttpxTransport,
)
from concierge.tools.conflicts import ScheduleCheckFailed
from concierge.tools.handles import InMemoryHandleStore
from concierge.tools.principal import PRINCIPAL_CONFIG_KEY
from concierge.tools.refusals import REFUSALS
from tests.unit.test_backend_http_writes import (
    ALICE,
    BIZ,
    GO_HOLD,
    LOC,
    LOCAL_START_TEXT,
    PROFILE,
    PROFILE_PATH,
    ROSTER,
    STAFF_PATH,
    START,
    _check,
)

BASE = "http://be.test"
INCOMPLETE = {"error": "profile completion required", "code": "profile_incomplete"}
FINISH_YOUR_PROFILE = REFUSALS["profile_incomplete"][1]
CALL = {"configurable": {PRINCIPAL_CONFIG_KEY: ALICE, "thread_id": "alice:incomplete"}}
TIMED = {
    "start_at": LOCAL_START_TEXT,
    "business_id": BIZ,
    "service": "Men's Haircut",
    "location_id": LOC,
}


class GoForAnIncompleteAccount:
    """Go's router for a caller whose account is Incomplete.

    ``refusal`` is the body every authenticated route answers with; ``None`` makes this an Active
    account instead, which is the positive control.
    """

    def __init__(
        self, refusal: dict[str, Any] | None = INCOMPLETE, *, refusal_status: int = 403
    ) -> None:
        self.refusal = refusal
        self.refusal_status = refusal_status
        self.requests: list[httpx.Request] = []

    def __call__(self, request: httpx.Request) -> httpx.Response:
        self.requests.append(request)
        path = request.url.path
        if path == PROFILE_PATH:
            return httpx.Response(200, json=PROFILE)
        if path == STAFF_PATH:
            return httpx.Response(200, json=ROSTER)
        if path == CALLER_PROFILE_PATH:
            return httpx.Response(200, json={"first_name": "Alice"})
        if self.refusal is not None:
            return httpx.Response(self.refusal_status, json=self.refusal)
        if path == MY_APPOINTMENTS_PATH:
            return httpx.Response(200, json=[])
        if path == SCHEDULE_CHECK_PATH:
            return httpx.Response(200, json=_check(day=[], previous=None))
        if path == HOLDS_PATH:
            return httpx.Response(201, json=GO_HOLD)
        return httpx.Response(404, json={"error": "not found"})

    @property
    def proposals(self) -> list[httpx.Request]:
        return [r for r in self.requests if r.url.path == HOLDS_PATH]

    def backend(self) -> HttpBackend:
        transport = HttpxTransport(
            session_factory=lambda: httpx.AsyncClient(transport=httpx.MockTransport(self))
        )
        return HttpBackend(base_url=BASE, transport=transport)

    def tools(self) -> dict[str, Any]:
        return {t.name: t for t in build_tools(self.backend(), handle_store=InMemoryHandleStore())}


async def _invoke(tools: dict[str, Any], name: str, **args: Any) -> str:
    message = await tools[name].ainvoke(
        {"name": name, "args": args, "id": "c1", "type": "tool_call"}, CALL
    )
    return str(message.content)


# --- (a) a read: my_bookings ------------------------------------------------------------------


async def test_my_bookings_on_an_incomplete_account_tells_them_to_finish_their_profile() -> None:
    go = GoForAnIncompleteAccount()

    said = await _invoke(go.tools(), "my_bookings")

    assert said == FINISH_YOUR_PROFILE
    assert "not available" not in said


async def test_the_read_refusal_keeps_its_code_and_never_the_backends_own_words() -> None:
    go = GoForAnIncompleteAccount()

    try:
        await go.backend().my_bookings(ALICE)
    except BackendError as exc:
        raised = exc
    else:
        raise AssertionError("an incomplete account's read must not look like an empty list")

    assert raised.code == "profile_incomplete"
    assert str(raised) == FINISH_YOUR_PROFILE
    assert "completion required" not in str(raised)  # INV-007: the sentence is ours


async def test_a_reschedule_on_an_incomplete_account_tells_them_to_finish_their_profile() -> None:
    go = GoForAnIncompleteAccount()

    said = await _invoke(
        go.tools(), "hold_reschedule_booking", booking_ref="SQ-1", new_start_at=LOCAL_START_TEXT
    )

    assert said == FINISH_YOUR_PROFILE
    assert go.proposals == []


async def test_a_read_refusal_with_no_code_is_still_the_generic_refusal() -> None:
    go = GoForAnIncompleteAccount({"error": "forbidden"})

    said = await _invoke(go.tools(), "my_bookings")

    assert said == "the booking system refused that request for this caller; it is not available"


async def test_a_read_refusal_with_a_code_we_do_not_know_is_still_the_generic_refusal() -> None:
    go = GoForAnIncompleteAccount({"error": "forbidden", "code": "something_new"})

    said = await _invoke(go.tools(), "my_bookings")

    assert said == "the booking system refused that request for this caller; it is not available"


# --- (b) a create proposal, which runs the schedule check first --------------------------------


async def test_a_create_hold_on_an_incomplete_account_tells_them_to_finish_their_profile() -> None:
    go = GoForAnIncompleteAccount()

    try:
        await capabilities.hold_create_booking(
            ALICE, go.backend(), BIZ, "Men's Haircut", "Marcus", START, LOC
        )
    except BackendError as exc:
        raised = exc
    else:
        raise AssertionError("an incomplete account must not be proposed a booking")

    assert not isinstance(raised, ScheduleCheckFailed)
    assert str(raised) == FINISH_YOUR_PROFILE
    assert "try again" not in str(raised)
    assert go.proposals == []  # the check refused, so nothing was proposed


async def test_the_create_hold_tool_says_the_profile_sentence_not_could_not_be_checked() -> None:
    go = GoForAnIncompleteAccount()

    said = await _invoke(go.tools(), "hold_create_booking", staff_name="Marcus", **TIMED)

    assert said == FINISH_YOUR_PROFILE
    assert "could not be checked" not in said
    assert go.proposals == []


async def test_a_timed_conflict_check_on_an_incomplete_account_says_the_profile_sentence() -> None:
    go = GoForAnIncompleteAccount()

    said = await _invoke(go.tools(), "check_schedule_conflicts", **TIMED)

    assert said == FINISH_YOUR_PROFILE


@pytest.mark.parametrize(
    ("body", "status"),
    [
        ({"error": "token expired"}, 401),  # an expired voice token: no code at all
        ({"error": "forbidden"}, 403),
        ({"error": "forbidden", "code": "something_new"}, 403),  # a code we cannot name
    ],
)
async def test_a_schedule_check_refused_without_a_known_code_says_what_the_scan_says(
    body: dict[str, Any], status: int
) -> None:
    """Only a code the contract names passes through as its refusal. Anything else says nothing
    about the slot, so a create must not say "not available" when the scan says "could not be
    checked" for the very same answer."""
    create = GoForAnIncompleteAccount(body, refusal_status=status)
    scan = GoForAnIncompleteAccount(body, refusal_status=status)

    said_by_create = await _invoke(
        create.tools(), "hold_create_booking", staff_name="Marcus", **TIMED
    )
    said_by_scan = await _invoke(scan.tools(), "check_schedule_conflicts", **TIMED)

    for said in (said_by_create, said_by_scan):
        assert "could not be checked" in said
        assert "not available" not in said
    assert create.proposals == []


async def test_control_a_schedule_check_that_fails_on_the_server_is_still_unchecked() -> None:
    go = GoForAnIncompleteAccount({"error": "boom"}, refusal_status=500)

    said = await _invoke(go.tools(), "hold_create_booking", staff_name="Marcus", **TIMED)

    assert "could not be checked" in said
    assert go.proposals == []


async def test_control_an_active_account_reaches_the_proposal() -> None:
    go = GoForAnIncompleteAccount(None)

    await _invoke(go.tools(), "hold_create_booking", staff_name="Marcus", **TIMED)

    assert [r.url.path for r in go.requests if r.method == "POST"][0] == SCHEDULE_CHECK_PATH
    assert len(go.proposals) == 1
    assert json.loads(go.proposals[0].content)["action"] == "create"
