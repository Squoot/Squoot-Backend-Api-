"""W-13: commit and release over HTTP — idempotency key, one retry, outcome unknown (#156).

Criteria proved here, by id: FR-003 (TC-003), FR-017 (TC-017), FR-019 (TC-019), FR-021 (TC-021,
TC-081), FR-024 (TC-024), FR-027 (TC-027), INV-003 (TC-066, TC-067 — the committed record),
INV-004 (TC-068), NFR-002 (TC-093), NFR-004 (TC-095). TC-072 (signature parity) is in
``test_stub_write_parity.py``; the commit-path refusal table is driven through the real
``confirm_hold`` in ``test_write_refusals.py`` and ``test_stub_write_parity.py``.

Every request goes through the real ``HttpxTransport`` into ``httpx.MockTransport``. The confirm
body is copied from Go's committed ``openapi.yaml`` (``HoldConfirmation``, ``AppointmentDetail``,
``AppointmentServiceLineDetail``), not from this service's own contract classes.
"""

from __future__ import annotations

import asyncio
import json
import re
import time
from datetime import UTC, datetime
from typing import Any

import httpx
import pytest
from langchain_core.messages import AIMessage, ToolMessage
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.types import Command

from concierge.brain.graph import build_graph
from concierge.config import LOCATION_CONFIG_KEY
from concierge.tools import build_tools, capabilities
from concierge.tools.backend import BackendError, CommitOutcomeUnknown, HoldExpired
from concierge.tools.backend_http import (
    HOLD_CONFIRM_PATH,
    HOLD_PATH,
    HOLDS_PATH,
    HttpBackend,
    HttpxTransport,
)
from concierge.tools.contracts import Booking, BookingStatus, WaitlistEntry, WaitlistStatus
from concierge.tools.handles import conversation_id_of, get_handle_store
from concierge.tools.principal import PRINCIPAL_CONFIG_KEY, Principal
from concierge.tools.refusals import REFUSALS
from tests.unit._caller_picked import caller_picked
from tests.unit.test_backend_http_writes import (
    ALICE,
    BASE,
    BIZ,
    HOLD,
    LOC,
    STAFF_MARCUS,
    START,
    SVC,
    Recorder,
    Server,
)
from tests.unit.vendor_boundary_detector import identifier_values

KEY = "sq-0123456789abcdef0123456789abcdef"
CONFIRM_PATH = HOLD_CONFIRM_PATH.format(hold_id=HOLD)
RELEASE_PATH = HOLD_PATH.format(hold_id=HOLD)

APPT = "aaaaaaaa-aaaa-4aaa-8aaa-aaaaaaaaaaa1"
CUSTOMER = "cccccccc-cccc-4ccc-8ccc-ccccccccccc1"
MOVED_FROM = "dddddddd-dddd-4ddd-8ddd-ddddddddddd1"
LINE_ID = "eeeeeeee-eeee-4eee-8eee-eeeeeeeeeee1"
BOOKING_REF = "SQ-7K2M9Q"
ENTRY = "ffffffff-ffff-4fff-8fff-fffffffffff1"


def go_confirmation(**overrides: Any) -> dict[str, Any]:
    """Go's ``HoldConfirmation`` for a create (201): ``appointment`` is an ``AppointmentDetail``."""
    body: dict[str, Any] = {
        "hold_id": HOLD,
        "action": "create",
        "business": {"id": BIZ, "name": "QuickClips Express"},
        "location": {"id": LOC, "timezone": "Australia/Brisbane"},
        "appointment": {
            "id": APPT,
            "business_id": BIZ,
            "location_id": LOC,
            "customer_id": CUSTOMER,
            "booking_ref": BOOKING_REF,
            "status": 2,
            "start_at": "2026-07-17T02:00:00Z",
            "end_at": "2026-07-17T02:30:00Z",
            "services": [
                {
                    "id": LINE_ID,
                    "service_id": SVC,
                    "service_name": "Men's Haircut",
                    "staff": {"id": STAFF_MARCUS, "name": "Marcus"},
                    "start_at": "2026-07-17T02:00:00Z",
                    "end_at": "2026-07-17T02:30:00Z",
                    "price": 65.0,
                    "currency": "AUD",
                }
            ],
            "rescheduled_from_id": MOVED_FROM,
            "a_field_go_may_add_later": True,
        },
    }
    body.update(overrides)
    return body


def go_waitlist_confirmation() -> dict[str, Any]:
    """``waitlist_entry`` is Go's ``waitlistEntryResponse``: ids and a local date, no names."""
    return {
        "hold_id": HOLD,
        "action": "join_waitlist",
        "business": {"id": BIZ, "name": "QuickClips Express"},
        "location": {"id": LOC, "timezone": "Australia/Brisbane"},
        "waitlist_entry": {
            "id": ENTRY,
            "business_id": BIZ,
            "location_id": LOC,
            "customer_id": CUSTOMER,
            "services": [{"service_id": SVC}],
            "date": "2026-07-17",
            "timeslots": [{"from": "10:00", "to": "12:00"}],
            "status": 1,
        },
    }


Answer = tuple[int, Any] | Exception | str


class CommitServer(Server):
    """The ``Server`` of the write tests plus the confirm route, answered from a script.

    ``confirms`` is the answer to each successive confirm: ``(status, body)``, an exception to
    raise (a timeout, an unreachable backend), or ``"hang"`` to never answer. The last entry
    repeats. Every request is remembered, so a count of requests is a count of attempts.
    """

    def __init__(
        self,
        confirms: list[Answer] | None = None,
        *,
        release: Answer = (204, None),
        **kwargs: Any,
    ) -> None:
        super().__init__(**kwargs)
        self.confirms: list[Answer] = (
            confirms if confirms is not None else [(201, go_confirmation())]
        )
        self.release = release
        self._confirm_calls = 0

    @property
    def confirm_requests(self) -> list[httpx.Request]:
        return [r for r in self.requests if r.url.path == CONFIRM_PATH]

    async def __call__(self, request: httpx.Request) -> httpx.Response:  # type: ignore[override]
        if request.url.path == CONFIRM_PATH:
            self.requests.append(request)
            answer = self.confirms[min(self._confirm_calls, len(self.confirms) - 1)]
            self._confirm_calls += 1
            return await self._answer(answer)
        if request.method == "DELETE" and request.url.path == RELEASE_PATH:
            self.requests.append(request)
            return await self._answer(self.release)
        return super().__call__(request)

    @staticmethod
    async def _answer(answer: Answer) -> httpx.Response:
        if isinstance(answer, Exception):
            raise answer
        if answer == "hang":
            await asyncio.sleep(3600)
        assert isinstance(answer, tuple)
        status, body = answer
        if body is None:
            return httpx.Response(status)
        return httpx.Response(status, json=body)


def make_commit_backend(
    server: CommitServer, recorder: Recorder | None = None, **kwargs: Any
) -> HttpBackend:
    transport = HttpxTransport(
        session_factory=lambda: httpx.AsyncClient(transport=httpx.MockTransport(server))
    )
    return HttpBackend(base_url=BASE, transport=transport, recorder=recorder, **kwargs)


def go_error(code: str) -> dict[str, str]:
    return {"error": "go's own text for Alice at 1 Brunswick St", "code": code}


# --- FR-003: the caller's own credential on commit and release ------------------------------------


async def test_tc003_commit_and_release_carry_the_callers_bearer_and_the_key_and_no_body() -> None:
    server = CommitServer()
    backend = make_commit_backend(server)

    await backend.confirm_hold(ALICE, HOLD, KEY)
    await backend.release_hold(ALICE, HOLD)

    confirm, release = server.requests
    assert (confirm.method, confirm.url.path) == ("POST", CONFIRM_PATH)
    assert (release.method, release.url.path) == ("DELETE", RELEASE_PATH)
    assert (
        confirm.headers["Authorization"] == release.headers["Authorization"] == "Bearer tok-alice"
    )
    assert confirm.headers["Idempotency-Key"] == KEY
    assert confirm.content == b"" and release.content == b""


async def test_tc003_control_a_caller_with_no_credential_makes_no_commit_or_release_request() -> (
    None
):
    server = CommitServer()
    backend = make_commit_backend(server)
    anonymous = Principal(user_id="usr_anon")

    with pytest.raises(BackendError):
        await backend.confirm_hold(anonymous, HOLD, KEY)
    with pytest.raises(BackendError):
        await backend.release_hold(anonymous, HOLD)

    assert server.requests == []


# --- FR-017: one key for one proposal in one conversation -----------------------------------------


async def test_tc017_the_same_key_rides_every_attempt_and_another_conversation_has_another() -> (
    None
):
    server = CommitServer([httpx.ReadTimeout("slow"), (201, go_confirmation())])
    backend = make_commit_backend(server)

    await capabilities.confirm_hold(ALICE, backend, HOLD, "thread-1")
    first, second = server.confirm_requests
    assert first.headers["Idempotency-Key"] == second.headers["Idempotency-Key"]
    assert first.headers["Idempotency-Key"] == capabilities.idempotency_key("thread-1", HOLD)

    other = CommitServer()
    await capabilities.confirm_hold(ALICE, make_commit_backend(other), HOLD, "thread-2")
    assert other.confirm_requests[0].headers["Idempotency-Key"] != first.headers["Idempotency-Key"]


# --- FR-019: what the model is told ---------------------------------------------------------------


async def test_tc019_a_commit_is_reported_with_reference_service_business_and_local_time() -> None:
    backend = make_commit_backend(CommitServer())

    booking = await backend.confirm_hold(ALICE, HOLD, KEY)

    assert isinstance(booking, Booking)
    assert booking.booking_ref == BOOKING_REF
    assert booking.service == "Men's Haircut"
    assert booking.business_name == "QuickClips Express"
    assert booking.staff_name == "Marcus"
    assert booking.status is BookingStatus.CONFIRMED
    assert booking.timezone == "Australia/Brisbane"
    assert booking.start_at == datetime(2026, 7, 17, 2, 0, tzinfo=UTC)
    # The instant is read in the location's own zone (12:00 in Brisbane), not UTC.
    assert booking.start_at.isoformat() == "2026-07-17T12:00:00+10:00"
    assert booking.end_at.isoformat() == "2026-07-17T12:30:00+10:00"
    assert (booking.business_id, booking.location_id) == (BIZ, LOC)


async def test_tc019_the_customer_and_the_rescheduled_from_identity_are_never_copied() -> None:
    booking = await make_commit_backend(CommitServer()).confirm_hold(ALICE, HOLD, KEY)

    assert isinstance(booking, Booking)
    everything = json.dumps(booking.model_dump(mode="json")) + repr(booking)
    assert CUSTOMER not in everything and MOVED_FROM not in everything
    assert APPT not in everything  # the appointment's own id is carried, never serialised
    assert booking.rescheduled_from_ref is None
    assert booking.appointment_id == APPT  # control: the identity IS captured, off-model


async def test_tc019_control_the_check_sees_an_identity_that_is_serialised() -> None:
    leaky = Booking(
        booking_ref=BOOKING_REF,
        business_id=BIZ,
        location_id=LOC,
        timezone="Australia/Brisbane",
        service="Cut",
        staff_name="",
        start_at=START,
        end_at=START,
        status=BookingStatus.CONFIRMED,
        rescheduled_from_ref=MOVED_FROM,
    )
    assert MOVED_FROM in json.dumps(leaky.model_dump(mode="json"))


async def test_tc019_a_committed_waitlist_entry_is_read_in_the_locations_zone() -> None:
    server = CommitServer([(201, go_waitlist_confirmation())])

    entry = await make_commit_backend(server).confirm_hold(ALICE, HOLD, KEY)

    assert isinstance(entry, WaitlistEntry)
    assert entry.status is WaitlistStatus.WAITING
    assert entry.preferred_from.isoformat() == "2026-07-17T10:00:00+10:00"
    assert entry.preferred_until.isoformat() == "2026-07-17T12:00:00+10:00"
    assert CUSTOMER not in json.dumps(entry.model_dump(mode="json"))


async def test_a_replayed_confirm_is_the_same_booking() -> None:
    server = CommitServer([(201, go_confirmation())])
    backend = make_commit_backend(server)

    first = await backend.confirm_hold(ALICE, HOLD, KEY)
    second = await backend.confirm_hold(ALICE, HOLD, KEY)

    assert first == second
    assert len(server.confirm_requests) == 2


@pytest.mark.parametrize(
    "answer",
    [
        (201, None),
        (201, []),
        (201, {"business": {"id": BIZ}, "location": {"id": LOC}}),
        (201, go_confirmation(location={"id": LOC, "timezone": "Not/AZone"})),
        (201, go_confirmation(appointment={"booking_ref": ""})),
        (201, go_confirmation(appointment=go_confirmation()["appointment"] | {"status": "x"})),
    ],
)
async def test_a_success_that_cannot_be_read_is_an_unknown_outcome_never_nothing_happened(
    answer: Answer,
) -> None:
    server = CommitServer([answer])

    with pytest.raises(CommitOutcomeUnknown):
        await make_commit_backend(server).confirm_hold(ALICE, HOLD, KEY)

    assert len(server.confirm_requests) == 1  # an answer that arrived is not retried


async def test_a_success_that_is_not_json_is_an_unknown_outcome() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(201, content=b"<html>")

    transport = HttpxTransport(
        session_factory=lambda: httpx.AsyncClient(transport=httpx.MockTransport(handler))
    )
    backend = HttpBackend(base_url=BASE, transport=transport)

    with pytest.raises(CommitOutcomeUnknown):
        await backend.confirm_hold(ALICE, HOLD, KEY)


# --- FR-021 / EC-006: one retry, same key ---------------------------------------------------------


async def test_tc021_a_timeout_then_a_server_error_is_two_requests_one_key_and_unknown() -> None:
    server = CommitServer([httpx.ReadTimeout("slow"), (503, {"error": "down"})])
    backend = make_commit_backend(server)

    with pytest.raises(CommitOutcomeUnknown) as caught:
        await backend.confirm_hold(ALICE, HOLD, KEY)

    first, second = server.confirm_requests
    assert first.headers["Idempotency-Key"] == second.headers["Idempotency-Key"] == KEY
    assert str(caught.value) == REFUSALS["hold_already_committed"][1]
    assert caught.value.code == "commit_outcome_unknown"


@pytest.mark.parametrize(
    "first",
    [httpx.ReadTimeout("slow"), httpx.ConnectError("down"), (500, None), (502, {"error": "bad"})],
)
async def test_tc021_each_kind_of_no_answer_is_retried_exactly_once(first: Answer) -> None:
    server = CommitServer([first, (201, go_confirmation())])

    booking = await make_commit_backend(server).confirm_hold(ALICE, HOLD, KEY)

    assert isinstance(booking, Booking)
    assert len(server.confirm_requests) == 2


async def test_tc021_two_failures_of_any_kind_stop_at_two_requests() -> None:
    server = CommitServer([httpx.ConnectError("down")])  # the last answer repeats

    with pytest.raises(CommitOutcomeUnknown):
        await make_commit_backend(server).confirm_hold(ALICE, HOLD, KEY)

    assert len(server.confirm_requests) == 2


@pytest.mark.parametrize("status", [400, 403, 404, 409, 410, 422])
async def test_tc021_control_a_client_error_is_an_answer_and_is_never_retried(status: int) -> None:
    server = CommitServer([(status, go_error("slot_taken")), (201, go_confirmation())])

    with pytest.raises(BackendError):
        await make_commit_backend(server).confirm_hold(ALICE, HOLD, KEY)

    assert len(server.confirm_requests) == 1


async def test_tc021_a_client_error_on_the_retry_is_still_its_refusal() -> None:
    server = CommitServer([httpx.ReadTimeout("slow"), (410, go_error("hold_expired"))])

    with pytest.raises(HoldExpired):
        await make_commit_backend(server).confirm_hold(ALICE, HOLD, KEY)

    assert len(server.confirm_requests) == 2


async def test_tc081_a_timeout_then_a_success_reports_the_booking_once() -> None:
    server = CommitServer([httpx.ReadTimeout("slow"), (201, go_confirmation())])
    recorder = Recorder()
    backend = make_commit_backend(server, recorder)

    booking = await capabilities.confirm_hold(ALICE, backend, HOLD, "thread-81")

    assert isinstance(booking, Booking) and booking.booking_ref == BOOKING_REF
    assert len(server.confirm_requests) == 2
    assert [r.outcome for r in recorder.records] == ["timeout", "ok"]


# --- FR-024: already committed ---------------------------------------------------------------------


async def test_tc024_already_committed_is_an_unknown_outcome_not_a_refusal() -> None:
    server = CommitServer([(409, go_error("hold_already_committed"))])

    with pytest.raises(CommitOutcomeUnknown) as caught:
        await make_commit_backend(server).confirm_hold(ALICE, HOLD, KEY)

    assert caught.value.code == "hold_already_committed"
    assert "outcome is unknown" in str(caught.value)
    assert len(server.confirm_requests) == 1


async def test_tc024_control_another_conflict_is_a_refusal_and_not_unknown() -> None:
    server = CommitServer([(409, go_error("slot_taken"))])

    with pytest.raises(BackendError) as caught:
        await make_commit_backend(server).confirm_hold(ALICE, HOLD, KEY)

    assert not isinstance(caught.value, CommitOutcomeUnknown)


# --- FR-027: releasing ----------------------------------------------------------------------------


@pytest.mark.parametrize(
    "answer",
    [
        (204, None),
        (404, go_error("hold_not_found")),
        (404, {"error": "not found"}),
        (410, go_error("hold_expired")),
        (410, go_error("hold_released")),
        (409, go_error("hold_already_committed")),
    ],
)
async def test_tc027_releasing_a_gone_lapsed_or_committed_hold_is_a_success(answer: Answer) -> None:
    server = CommitServer(release=answer)

    assert await make_commit_backend(server).release_hold(ALICE, HOLD) is None

    assert len(server.releases) == 1


@pytest.mark.parametrize(
    "answer",
    [
        (409, go_error("slot_taken")),
        (403, go_error("profile_incomplete")),
        (500, None),
        (422, go_error("invalid_hold_request")),
        httpx.ReadTimeout("slow"),
    ],
)
async def test_tc027_control_any_other_failure_still_raises(answer: Answer) -> None:
    server = CommitServer(release=answer)

    with pytest.raises(BackendError):
        await make_commit_backend(server).release_hold(ALICE, HOLD)


# --- NFR-002: the outcome is bounded --------------------------------------------------------------


async def test_tc093_a_backend_that_never_answers_is_an_outcome_within_twice_the_bound_plus_one() -> (
    None
):
    write_timeout = 0.2
    server = CommitServer(["hang"])
    recorder = Recorder()
    backend = make_commit_backend(server, recorder, write_timeout=write_timeout)

    started = time.monotonic()
    with pytest.raises(CommitOutcomeUnknown):
        await backend.confirm_hold(ALICE, HOLD, KEY)
    elapsed = time.monotonic() - started

    assert len(server.confirm_requests) == 2
    assert elapsed < 2 * write_timeout + 1
    assert elapsed >= 2 * write_timeout * 0.9  # control: both attempts really waited their bound
    assert [r.outcome for r in recorder.records] == ["timeout", "timeout"]


# --- NFR-004: one call record per request ---------------------------------------------------------


async def test_tc095_propose_commit_and_release_leave_exactly_three_call_records() -> None:
    server = CommitServer()
    recorder = Recorder()
    backend = make_commit_backend(server, recorder)

    await backend._post("create_hold", HOLDS_PATH, ALICE, {"action": "create"})
    await backend.confirm_hold(ALICE, HOLD, KEY)
    await backend.release_hold(ALICE, HOLD)

    assert [(r.tool, r.outcome) for r in recorder.records] == [
        ("create_hold", "ok"),
        ("confirm_hold", "ok"),
        ("release_hold", "ok"),
    ]


async def test_tc095_control_a_retried_commit_is_two_requests_and_so_two_records() -> None:
    recorder = Recorder()
    server = CommitServer([(500, None), (201, go_confirmation())])

    await make_commit_backend(server, recorder).confirm_hold(ALICE, HOLD, KEY)

    assert [(r.tool, r.outcome) for r in recorder.records] == [
        ("confirm_hold", "error"),
        ("confirm_hold", "ok"),
    ]
    assert len(server.confirm_requests) == 2


async def test_a_commit_record_carries_no_body_field_and_no_key() -> None:
    recorder = Recorder()
    server = CommitServer([httpx.ReadTimeout(f"slow {KEY}"), (201, go_confirmation())])
    await make_commit_backend(server, recorder).confirm_hold(ALICE, HOLD, KEY)

    fields = [f for r in recorder.records for f in (r.tool, r.outcome, r.reason)]
    for needle in (BOOKING_REF, "QuickClips Express", APPT, CUSTOMER, "Marcus"):
        assert not any(needle in f for f in fields), needle
    # control: the same scan does find a body when the enabled recording is on
    loud = Recorder()
    await make_commit_backend(CommitServer(), loud, record_response_body=True).confirm_hold(
        ALICE, HOLD, KEY
    )
    assert any(BOOKING_REF in f for r in loud.records for f in (r.tool, r.outcome, r.reason))


# --- INV-004: the model never supplies or receives a key ------------------------------------------


def _every_schema_text(backend: Any) -> str:
    tools = build_tools(backend)
    return json.dumps(
        [
            {"name": t.name, "args": t.args_schema.model_json_schema() if t.args_schema else {}}
            for t in tools
        ],
        default=str,
    )


def test_tc068_no_tool_takes_an_idempotency_key_and_the_check_can_fail() -> None:
    schema_text = _every_schema_text(make_commit_backend(CommitServer()))

    assert "idempotency" not in schema_text.lower()
    assert "Idempotency" not in schema_text
    # Positive control: the same scan finds a key argument when one is injected.
    injected = schema_text + json.dumps({"idempotency_key": {"type": "string"}})
    assert "idempotency" in injected.lower()


# --- INV-003 / INV-004 through the real graph, the real client, the real wire shapes ----------------


class RecordingModel:
    def __init__(self, responses: list[AIMessage]) -> None:
        self._responses = list(responses)
        self.seen: list[Any] = []

    async def ainvoke(self, messages: Any, config: Any = None, **kwargs: Any) -> AIMessage:
        self.seen.append(messages)
        if self._responses:
            return self._responses.pop(0)
        return AIMessage(content="Anything else?")

    @property
    def vendor_payload(self) -> str:
        parts: list[str] = []
        for turn in self.seen:
            for message in turn:
                parts.append(str(getattr(message, "content", "")))
                if getattr(message, "tool_calls", None):
                    parts.append(str(message.tool_calls))
        return "\n".join(parts)


async def _propose_yes_commit(
    thread: str,
    *,
    confirms: list[Answer] | None = None,
) -> tuple[CommitServer, RecordingModel, Any, Any]:
    """Propose a create through the real graph and a real ``HttpBackend``, say yes, and commit."""
    server = CommitServer(confirms)
    backend = make_commit_backend(server)
    config = {
        "configurable": {
            PRINCIPAL_CONFIG_KEY: ALICE,
            "thread_id": thread,
            LOCATION_CONFIG_KEY: (-27.4698, 153.0251),
        }
    }
    handles = await get_handle_store().substitute(
        conversation_id_of(config), {"business_id": BIZ, "location_id": LOC}
    )
    call = {
        "name": "hold_create_booking",
        "args": {
            "business_id": handles["business_id"],
            "service": "Men's Haircut",
            "staff_name": "Marcus",
            "start_at": START.isoformat(),
            "location_id": handles["location_id"],
        },
        "id": "call_hold_1",
        "type": "tool_call",
    }
    model = RecordingModel([AIMessage(content="", tool_calls=[call])])
    graph = build_graph(backend, checkpointer=InMemorySaver(), model_factory=lambda t, tools: model)
    paused = await graph.ainvoke(
        {"messages": caller_picked(call), "pending_confirmation": None}, config=config
    )
    assert "__interrupt__" in paused
    model._responses.append(AIMessage(content="Booked!"))
    resumed = await graph.ainvoke(Command(resume={"confirmed": True}), config=config)
    assert "__interrupt__" not in resumed
    return server, model, resumed, config


async def test_tc066_a_committed_record_over_the_real_client_reaches_the_vendor_with_no_identifier() -> (
    None
):
    server, model, resumed, _config = await _propose_yes_commit("alice:tc066")

    assert len(server.confirm_requests) == 1  # a count, not just a final state
    confirm_reply = next(
        m for m in resumed["messages"] if isinstance(m, ToolMessage) and m.name == "confirm_hold"
    )
    assert BOOKING_REF not in str(confirm_reply.content)  # handle-substituted, as every read is
    payload = model.vendor_payload
    assert (
        "Booked and confirmed" in payload
    )  # the commit reached the model: the scan below is over something
    booking = Booking.model_validate({**confirm_reply.artifact, "status": 2})
    ids = identifier_values(confirm_reply.artifact) | {
        APPT,
        CUSTOMER,
        MOVED_FROM,
        LINE_ID,
        SVC,
        STAFF_MARCUS,
        HOLD,
        KEY,
        BIZ,
        LOC,
        BOOKING_REF,
    }
    assert booking.booking_ref == BOOKING_REF
    leaked = sorted(i for i in ids if i in payload)
    assert leaked == []


async def test_tc067_control_with_substitution_off_the_same_scan_finds_the_nested_identifiers(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    async def passthrough(conversation_id: str, record: dict[str, Any]) -> dict[str, Any]:
        return dict(record)

    # Switched off before the proposal too: the "handles" the model is given are the raw ids.
    monkeypatch.setattr(get_handle_store(), "substitute", passthrough)

    _server, _model, resumed, _config = await _propose_yes_commit("alice:tc067")

    # #158: the commit's model-facing text no longer carries the record at all, so identifiers stay
    # out of it even with the substitution layer switched off — the guarantee is structural, not a
    # property of the handle store. (The payload as a whole still holds the raw ids the model's own
    # hold call carried, because the handles were switched off before the proposal too.)
    confirm_reply = next(
        m for m in resumed["messages"] if isinstance(m, ToolMessage) and m.name == "confirm_hold"
    )
    content = str(confirm_reply.content)
    assert BIZ not in content and LOC not in content and BOOKING_REF not in content
    # Positive control: the same scan DOES find them in the real record the app's card receives.
    artifact_text = str(confirm_reply.artifact)
    assert BIZ in artifact_text and LOC in artifact_text and BOOKING_REF in artifact_text


async def test_tc019_a_commit_over_the_real_client_says_the_reference_is_in_the_app() -> None:
    """#158: over HttpBackend the commit's text carries no handle and no reference, and says so."""
    _server, _model, resumed, _config = await _propose_yes_commit("alice:tc019")

    confirm_reply = next(
        m for m in resumed["messages"] if isinstance(m, ToolMessage) and m.name == "confirm_hold"
    )
    content = str(confirm_reply.content)
    assert not re.search(r"h_[0-9a-f]+", content), content
    assert BOOKING_REF not in content
    assert "reference is in the caller's app" in content
    assert "Men's Haircut" in content
    assert confirm_reply.artifact["booking_ref"] == BOOKING_REF  # the app's card still gets it


async def test_tc068_no_result_the_model_receives_over_a_commit_carries_a_key() -> None:
    server, model, resumed, _config = await _propose_yes_commit("alice:tc068")

    key = server.confirm_requests[0].headers["Idempotency-Key"]
    assert key.startswith("sq-") and len(server.confirm_requests) == 1
    assert key not in model.vendor_payload
    assert key not in " ".join(str(m.content) for m in resumed["messages"])
    # Positive control: the same scan finds a key that IS in a payload.
    assert key in model.vendor_payload + key


async def test_a_commit_that_goes_unanswered_through_the_graph_says_unknown_and_does_not_release() -> (
    None
):
    server, model, resumed, _config = await _propose_yes_commit(
        "alice:unknown", confirms=[httpx.ReadTimeout("slow"), (503, {"error": "down"})]
    )

    assert len(server.confirm_requests) == 2
    assert server.releases == []  # a commit that may have landed is never released
    reply = next(
        m
        for m in resumed["messages"]
        if isinstance(m, ToolMessage) and m.tool_call_id == "call_hold_1"
    )
    assert "outcome is unknown" in str(reply.content)
    assert "my_bookings" in str(reply.content)
