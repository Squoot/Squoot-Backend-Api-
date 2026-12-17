"""Contract test: Go's REAL captured booking-hold responses through the concierge's ``HttpBackend`` (#156).

The fixtures in ``tests/fixtures/go_booking_holds/`` are the exact bytes Go's handlers returned
(squoot ``8008d849``, PR #1308, real handlers on Postgres; see ``SOURCE.md``). Every other write
test in this suite feeds the client a body this repo wrote from Go's spec; this one feeds it the
bytes Go actually sent, through the real ``HttpxTransport`` into ``httpx.MockTransport``, so a
wrong offset, a reordered or space-padded JSONB body, an escaped ``&`` or a missing field fails
here rather than in a live call.

Every fixture file has an expected outcome in ``EXPECTED_OUTCOME``; a fixture added without one
fails ``test_every_fixture_has_an_expected_outcome``.
"""

from __future__ import annotations

import json
import logging
import re
from collections.abc import Callable
from datetime import UTC, datetime
from pathlib import Path
from typing import Any
from zoneinfo import ZoneInfo

import httpx
import pytest
from langchain_core.messages import AIMessage, ToolMessage
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.types import Command

from concierge.brain.graph import _committed_content, build_graph
from concierge.config import LOCATION_CONFIG_KEY
from concierge.tools.backend import (
    BackendError,
    CommitOutcomeUnknown,
    HoldExpired,
    SlotTaken,
)
from concierge.tools.backend_http import (
    HOLDS_PATH,
    MARKETPLACE_PROFILE_PATH,
    HttpBackend,
    HttpxTransport,
    _parse_hold,
)
from concierge.tools.contracts import (
    Booking,
    BookingStatus,
    Hold,
    HoldAction,
    WaitlistEntry,
    WaitlistStatus,
)
from concierge.tools.handles import conversation_id_of, get_handle_store
from concierge.tools.principal import PRINCIPAL_CONFIG_KEY, Principal
from concierge.tools.refusals import BUG_CLASS_CODES, REFUSALS, ROUTE_NOT_AVAILABLE_CODE
from tests.unit._caller_picked import caller_picked
from tests.unit.test_backend_http_writes import _check
from tests.unit.vendor_boundary_detector import identifier_values

FIXTURES = Path(__file__).resolve().parent.parent / "fixtures" / "go_booking_holds"
BASE = "http://be.test"
ALICE = Principal(user_id="usr_alice", access_token="tok-alice")

# The fixture world (_README.md "Fixture data"): ids are the ones Go minted in the capture run.

BNE = ZoneInfo("Australia/Brisbane")
BLOOM = "a8d2147c-e4a9-4b55-b104-e50ba46041ba"
VALLEY = "f40fda7c-7be3-4e28-87ab-a6cfaaea6018"
CUT = "f836e73e-30b6-4f38-a7ab-8b0eebc6dc04"
BALAYAGE = "021a41bf-1508-43b8-9ee0-3fe8c3225493"
MIA = "675b99fc-9a48-45a5-9ee7-5859a1f59416"
LIAM = "d7130c96-4c35-4a07-b19a-bd8a4649b311"
CUT_NAME = "Women's Cut & Blow-Dry"

PROFILE: dict[str, Any] = {
    "business": {"id": BLOOM, "name": "Bloom Hair Studio", "currency": "AUD"},
    "location": {"id": VALLEY, "timezone": "Australia/Brisbane"},
    "services": [
        {"id": CUT, "name": CUT_NAME, "price_type": "fixed"},
        {"id": BALAYAGE, "name": "Balayage", "price_type": "from"},
    ],
}
ROSTER: list[dict[str, Any]] = [
    {"id": MIA, "display_name": "Mia Thompson"},
    {"id": LIAM, "display_name": "Liam Chen"},
]
PROFILE_PATH = MARKETPLACE_PROFILE_PATH.format(business_id=BLOOM)
HOLD_ID_RE = re.compile(r"/booking-holds/([^/]+)")


def load(name: str) -> dict[str, Any]:
    return json.loads((FIXTURES / f"{name}.json").read_text(encoding="utf-8"))  # type: ignore[no-any-return]


FIXTURE_NAMES = sorted(p.stem for p in FIXTURES.glob("*.json"))


def wire(fixture: dict[str, Any]) -> httpx.Response:
    """The response exactly as Go sent it: status, headers and the raw body bytes."""
    return httpx.Response(
        fixture["status"],
        headers=fixture["headers"],
        content=fixture["body"].encode("utf-8"),
    )


class GoServer:
    """The backend: reads are answered from the fixture world, the hold routes from fixtures."""

    def __init__(
        self,
        *,
        propose: str | None = None,
        confirm: str | None = None,
        release: str | None = None,
    ) -> None:
        self.propose, self.confirm, self.release = propose, confirm, release
        self.requests: list[httpx.Request] = []

    def __call__(self, request: httpx.Request) -> httpx.Response:
        self.requests.append(request)
        path = request.url.path
        if path == PROFILE_PATH:
            return httpx.Response(200, json=PROFILE)
        if path.endswith("/staff"):
            return httpx.Response(200, json=ROSTER)
        if request.method == "POST" and path == HOLDS_PATH and self.propose:
            return wire(load(self.propose))
        if request.method == "POST" and path.endswith("/confirm") and self.confirm:
            return wire(load(self.confirm))
        if request.method == "DELETE" and path.startswith(HOLDS_PATH + "/") and self.release:
            return wire(load(self.release))
        if "schedule" in path:  # the caller's schedule check: an empty day, nothing near the slot
            return httpx.Response(200, json=_check(day=[], overlaps=[], previous=None, next=None))
        raise AssertionError(f"unexpected request {request.method} {path}")

    @property
    def releases(self) -> list[httpx.Request]:
        return [r for r in self.requests if r.method == "DELETE"]


def make_backend(server: GoServer) -> HttpBackend:
    transport = HttpxTransport(
        session_factory=lambda: httpx.AsyncClient(transport=httpx.MockTransport(server))
    )
    return HttpBackend(base_url=BASE, transport=transport)


# --- driving each route -----------------------------------------------------------------------

START = datetime(2026, 10, 8, 0, 0, tzinfo=UTC)  # 10:00 in Brisbane
APPOINTMENT = "2471c75b-3dc9-438d-81ec-691f15071efc"
GO_HOLD_ID = "05eefb4e-427d-407a-8df3-2712e30c1e29"
KEY = "sq-0123456789abcdef0123456789abcdef"


async def propose_create(backend: HttpBackend) -> Hold:
    return await backend.create_hold(
        ALICE,
        HoldAction.CREATE,
        business_id=BLOOM,
        service="Balayage",
        staff_name="Liam Chen",
        start_at=START,
    )


async def propose_cancel(backend: HttpBackend) -> Hold:
    return await backend.create_hold(
        ALICE,
        HoldAction.CANCEL,
        business_id=BLOOM,
        service=CUT_NAME,
        appointment_id=APPOINTMENT,
        reason="Something has come up",
    )


async def propose_reschedule(backend: HttpBackend) -> Hold:
    return await backend.create_hold(
        ALICE,
        HoldAction.RESCHEDULE,
        business_id=BLOOM,
        service=CUT_NAME,
        appointment_id="91341c96-cd9a-4805-93cd-f8d48d5d8f5c",
        start_at=datetime(2026, 10, 12, 0, 0, tzinfo=UTC),
    )


async def propose_waitlist(backend: HttpBackend) -> Hold:
    return await backend.create_hold(
        ALICE,
        HoldAction.JOIN_WAITLIST,
        business_id=BLOOM,
        service=CUT_NAME,
        staff_name="Mia Thompson",
        start_at=datetime(2026, 10, 8, 10, 0, tzinfo=BNE),
        preferred_from=datetime(2026, 10, 8, 10, 0, tzinfo=BNE),
        preferred_until=datetime(2026, 10, 8, 12, 0, tzinfo=BNE),
    )


PROPOSERS: dict[str, Callable[[HttpBackend], Any]] = {
    "create": propose_create,
    "cancel": propose_cancel,
    "reschedule": propose_reschedule,
    "join_waitlist": propose_waitlist,
}


def route_of(name: str) -> str:
    """Which client path a fixture arrives on, from the request Go captured it for."""
    request = load(name)["request"]
    if request["method"] == "DELETE":
        return "release"
    if request["path"].endswith("/confirm") or request["method"] == "GET":
        # No client read path exists for GET /booking-holds/{id}; the one error captured on it
        # (hold_not_found) is the same body a confirm or release gets for a missing hold.
        return "commit"
    return "propose"


def proposal_action_of(name: str) -> str:
    action = str(json.loads(load(name)["request"]["body"])["action"])
    # Go's one non-action 422: an action it has never heard of ("teleport"). We cannot send one,
    # so the nearest request we do send is a create, which the fixture then answers.
    return action if action in PROPOSERS else "create"


# --- the table: every fixture has an expected outcome ----------------------------------------------

EXPECTED_OUTCOME: dict[str, str] = {
    "create_hold_create": "Hold(create)",
    "create_hold_cancel": "Hold(cancel)",
    "create_hold_reschedule": "Hold(reschedule)",
    "create_hold_join_waitlist": "Hold(join_waitlist)",
    "confirm_create": "Booking(PENDING)",
    "confirm_replay": "Booking(PENDING), equal to confirm_create",
    "confirm_cancel": "Booking(CANCELLED)",
    "confirm_reschedule": "Booking(PENDING)",
    "confirm_join_waitlist": "WaitlistEntry(WAITING)",
    "delete_204": "release returns",
    "delete_committed_409": "release returns",
    "get_hold": "_parse_hold accepts",
    "get_hold_committed": "_parse_hold accepts",
}
EXPECTED_OUTCOME |= {
    f"err_{name}": name
    for name in (
        "already_waiting beyond_booking_window booking_not_cancellable booking_not_found "
        "business_not_bookable date_in_past hold_already_committed_confirm hold_expired_410 "
        "hold_limit_reached hold_not_found hold_released_410 hold_stale idempotency_key_required "
        "idempotency_key_reused inside_cancellation_window invalid_hold_request invalid_timeslot "
        "location_mismatch location_not_bookable off_grid profile_incomplete_403 "
        "service_not_bookable slot_taken slot_unavailable staff_not_bookable start_in_past "
        "too_soon waitlist_disabled waitlist_window_too_soon"
    ).split()
}


def test_every_fixture_has_an_expected_outcome() -> None:
    assert len(FIXTURE_NAMES) == 42
    assert set(FIXTURE_NAMES) == set(EXPECTED_OUTCOME)


def test_the_fixture_bodies_are_go_s_bytes_not_a_rewrite() -> None:
    """The escaped ``&`` and the JSONB padding are what make these fixtures worth having."""
    assert "\\u0026" in load("create_hold_cancel")["body"]  # a hold body escapes the ampersand
    assert (
        '"action": "create", ' in load("confirm_create")["body"]
        or '": "' in (load("confirm_create")["body"])
    )  # a confirm body is stored JSONB: a space after the colon
    assert load("delete_204")["body"] == "" and load("delete_204")["status"] == 204


# --- propose: create_hold_* ------------------------------------------------------------------------


async def test_create_hold_create_reads_back_a_balayage_as_a_starting_price() -> None:
    server = GoServer(propose="create_hold_create")

    hold = await propose_create(make_backend(server))

    fixture = json.loads(load("create_hold_create")["body"])
    assert hold.action is HoldAction.CREATE and hold.hold_id == fixture["hold_id"]
    assert hold.timezone == "Australia/Brisbane"
    assert (hold.business_id, hold.business_name) == (BLOOM, "Bloom Hair Studio")
    assert (hold.service, hold.staff_name) == ("Balayage", "Liam Chen")
    assert hold.start_at == START and hold.start_at.astimezone(BNE).hour == 10
    assert hold.end_at == datetime(2026, 10, 8, 2, 0, tzinfo=UTC)
    assert hold.expires_at == datetime(2026, 10, 7, 9, 5, tzinfo=UTC)
    # Balayage is price_type 2: "from", never an exact figure the caller was not promised.
    assert hold.summary.startswith("Shall I book a Balayage with Liam Chen at Bloom")
    assert ", from " in hold.summary and "from 220 Australian dollars" in hold.summary, hold.summary
    assert "10" in hold.summary or "ten" in hold.summary
    # The body we sent names the same identities Go's own request did.
    (post,) = [r for r in server.requests if r.method == "POST"]
    sent, captured = (
        json.loads(post.content),
        json.loads(load("create_hold_create")["request"]["body"]),
    )
    assert set(sent) == set(captured)
    assert {k: v for k, v in sent.items() if k != "start_at"} == {
        k: v for k, v in captured.items() if k != "start_at"
    }
    assert datetime.fromisoformat(sent["start_at"]) == datetime.fromisoformat(captured["start_at"])


async def test_create_hold_cancel_names_the_bookings_time_and_no_price() -> None:
    hold = await propose_cancel(make_backend(GoServer(propose="create_hold_cancel")))

    assert hold.action is HoldAction.CANCEL and hold.timezone == "Australia/Brisbane"
    assert hold.service == CUT_NAME  # "&" unescaped: "&" in the bytes, "&" once parsed
    assert hold.business_name == "Bloom Hair Studio"
    assert hold.staff_name == "Mia Thompson"
    assert hold.previous_start_at == datetime(2026, 10, 10, 0, 0, tzinfo=UTC)
    assert hold.start_at is None and hold.end_at is None  # a cancel takes no slot
    assert hold.booking_ref == "5RX64332" and hold.reason == "Something has come up"
    assert hold.summary.startswith(
        f"Shall I cancel your {CUT_NAME} with Mia Thompson at Bloom Hair Studio on "
    )
    assert "ten" in hold.summary.lower() and "Saturday" in hold.summary
    assert not re.search(r"\$|dollar|eighty|price|charge|\d+\.\d\d", hold.summary), hold.summary
    assert "\\u0026" not in hold.summary and "\\u0026" not in str(hold.service)


async def test_create_hold_reschedule_reads_back_from_the_old_time_to_the_new_one() -> None:
    hold = await propose_reschedule(make_backend(GoServer(propose="create_hold_reschedule")))

    assert hold.action is HoldAction.RESCHEDULE and hold.service == CUT_NAME
    assert hold.previous_start_at == datetime(2026, 10, 11, 0, 0, tzinfo=UTC)  # Sunday 10:00
    assert hold.start_at == datetime(2026, 10, 12, 0, 0, tzinfo=UTC)  # Monday 10:00
    assert hold.end_at == datetime(2026, 10, 12, 1, 0, tzinfo=UTC)
    summary = hold.summary
    assert summary.startswith(
        f"Shall I move your {CUT_NAME} with Mia Thompson at Bloom Hair Studio from "
    )
    from_part, to_part = summary.split(" from ", 1)[1].split(" to ", 1)
    assert "Sunday" in from_part and "Monday" not in from_part
    assert "Monday" in to_part and "Sunday" not in to_part


async def test_create_hold_join_waitlist_names_the_business_service_day_and_window() -> None:
    hold = await propose_waitlist(make_backend(GoServer(propose="create_hold_join_waitlist")))

    assert hold.action is HoldAction.JOIN_WAITLIST and hold.timezone == "Australia/Brisbane"
    assert (hold.business_name, hold.service) == ("Bloom Hair Studio", CUT_NAME)
    assert hold.start_at == datetime(2026, 10, 8, 10, 0, tzinfo=BNE)
    assert hold.preferred_until == datetime(2026, 10, 8, 12, 0, tzinfo=BNE)
    assert hold.end_at is None  # a waitlist hold has no slot of its own
    summary = hold.summary
    assert "waitlist" in summary.lower()
    assert CUT_NAME in summary and "Bloom Hair Studio" in summary
    assert "Thursday" in summary and "eighth" in summary
    assert re.search(r"\b(10|ten)\b", summary) and re.search(
        r"\b(12|twelve)\b|midday|noon", summary
    )


@pytest.mark.parametrize(
    ("name", "action"),
    [
        ("create_hold_create", "create"),
        ("create_hold_cancel", "cancel"),
        ("create_hold_reschedule", "reschedule"),
        ("create_hold_join_waitlist", "join_waitlist"),
    ],
)
async def test_the_summary_carries_no_identifier_and_the_hold_keeps_its_id(
    name: str, action: str
) -> None:
    hold = await PROPOSERS[action](make_backend(GoServer(propose=name)))

    body = json.loads(load(name)["body"])
    assert hold.hold_id == body["hold_id"]
    for value in (
        identifier_values(body)
        | {body["hold_id"]}
        | ({body["booking_ref"]} if body.get("booking_ref") else set())
    ):
        assert value not in hold.summary, value


# --- confirm: confirm_* ----------------------------------------------------------------------------


async def confirm(name: str) -> Booking | WaitlistEntry:
    return await make_backend(GoServer(confirm=name)).confirm_hold(ALICE, GO_HOLD_ID, KEY)


async def test_confirm_create_is_a_pending_booking_in_the_locations_zone() -> None:
    booking = await confirm("confirm_create")

    assert isinstance(booking, Booking)
    assert booking.status is BookingStatus.PENDING
    assert booking.timezone == "Australia/Brisbane"
    assert (booking.business_id, booking.business_name) == (BLOOM, "Bloom Hair Studio")
    assert booking.location_id == VALLEY
    assert (booking.service, booking.staff_name) == (CUT_NAME, "Mia Thompson")
    assert booking.start_at == datetime(2026, 10, 9, 0, 0, tzinfo=UTC)
    assert booking.start_at.utcoffset() == BNE.utcoffset(datetime(2026, 10, 9))  # Brisbane-zoned
    assert booking.end_at == datetime(2026, 10, 9, 1, 0, tzinfo=UTC)
    assert booking.booking_ref and booking.appointment_id and booking.rescheduled_from_ref is None


async def test_confirm_replay_is_the_same_booking_as_the_first_confirm() -> None:
    first, replay = await confirm("confirm_create"), await confirm("confirm_replay")

    assert load("confirm_replay")["body"] == load("confirm_create")["body"]  # Go: byte-identical
    assert load("confirm_replay")["headers"]["Idempotent-Replayed"] == "true"
    assert first == replay and first.appointment_id == replay.appointment_id


async def test_confirm_cancel_is_a_cancelled_booking_with_the_same_instants() -> None:
    booking = await confirm("confirm_cancel")

    assert isinstance(booking, Booking) and booking.status is BookingStatus.CANCELLED
    assert (booking.service, booking.business_name) == (CUT_NAME, "Bloom Hair Studio")
    # Go sent "+10:00" here and "Z" on the hold: the same instant either way.
    assert booking.start_at == datetime(2026, 10, 10, 0, 0, tzinfo=UTC)
    assert booking.end_at == datetime(2026, 10, 10, 1, 0, tzinfo=UTC)
    assert booking.start_at.astimezone(BNE).hour == 10 and booking.timezone == "Australia/Brisbane"
    assert "+10:00" in load("confirm_cancel")["body"]  # control: the offset form really was sent


async def test_confirm_reschedule_is_the_replacement_booking_with_no_previous_ref() -> None:
    booking = await confirm("confirm_reschedule")

    assert isinstance(booking, Booking) and booking.status is BookingStatus.PENDING
    assert booking.start_at == datetime(2026, 10, 12, 0, 0, tzinfo=UTC)
    # Go names the old appointment by id (rescheduled_from_id); that is not a booking reference.
    assert booking.rescheduled_from_ref is None
    assert "rescheduled_from_id" in load("confirm_reschedule")["body"]  # control: Go did send it
    assert booking.service == CUT_NAME  # "&" read back plain


async def test_confirm_join_waitlist_is_a_waiting_entry_with_the_window_and_no_service_name() -> (
    None
):
    entry = await confirm("confirm_join_waitlist")

    assert isinstance(entry, WaitlistEntry) and entry.status is WaitlistStatus.WAITING
    assert entry.timezone == "Australia/Brisbane" and entry.business_id == BLOOM
    assert entry.preferred_from == datetime(2026, 10, 8, 10, 0, tzinfo=BNE)
    assert entry.preferred_until == datetime(2026, 10, 8, 12, 0, tzinfo=BNE)
    # Go's entry names services by id only; the graph fills the name from the hold (see below).
    assert entry.service == ""
    assert "service_name" not in load("confirm_join_waitlist")["body"]  # control


# --- what the model is told after a commit: _committed_content -----------------------------------


async def committed_text(name: str, action: str, *, service: str | None = None) -> str:
    record = await confirm(name)
    if isinstance(record, WaitlistEntry) and not record.service and service:
        record = record.model_copy(update={"service": service})  # what the graph's confirm does
    return _committed_content(
        action, record.model_dump(mode="json"), business_name="Bloom Hair Studio"
    )


@pytest.mark.parametrize(
    ("name", "action", "lead"),
    [
        ("confirm_create", "create", "Requested: "),
        ("confirm_replay", "create", "Requested: "),
        ("confirm_cancel", "cancel", "Cancelled: "),
        ("confirm_reschedule", "reschedule", "Move requested: "),
        ("confirm_join_waitlist", "join_waitlist", "Added to the waitlist: "),
    ],
)
async def test_committed_content_says_what_happened_and_names_no_identifier(
    name: str, action: str, lead: str
) -> None:
    text = await committed_text(name, action, service=CUT_NAME)

    assert text.startswith(lead), text
    assert CUT_NAME in text and "Bloom Hair Studio" in text, text
    assert "reference is in the caller's app" in text
    body = json.loads(load(name)["body"])
    ids = identifier_values(body) | {body["hold_id"]}
    for value in ids:
        assert value not in text, value
    assert not re.search(r"h_[0-9a-f]{8}|[0-9a-f]{8}-[0-9a-f]{4}", text)
    if action != "join_waitlist":
        assert "Mia Thompson" in text
        assert re.search(r"\b(10|ten)\b", text), text  # Brisbane 10:00, not UTC midnight
    else:
        assert (
            "Thursday" in text and "between" in text and re.search(r"\b(12|twelve)\b|midday", text)
        )


@pytest.mark.parametrize(
    ("name", "action", "pending_lead", "confirmed_lead"),
    [
        ("confirm_create", "create", "Requested: ", "Booked and confirmed: "),
        ("confirm_reschedule", "reschedule", "Move requested: ", "Moved and confirmed: "),
    ],
)
async def test_156_confirmed_is_spoken_only_for_a_confirmed_record(
    name: str, action: str, pending_lead: str, confirmed_lead: str
) -> None:
    """A pending record is a request the venue has yet to accept. #156 stopped it being called
    "confirmed"; on 2026-10-09 it was still called "Booked" (booking QLYYNBEL, Go status pending),
    so it now leads as a request and the model is told never to say booked, moved or confirmed."""
    record = (await confirm(name)).model_dump(mode="json")
    assert record["status"] == "pending"  # Go's real fixture: status 1

    pending = _committed_content(action, record, business_name="Bloom Hair Studio")
    assert pending.startswith(pending_lead), pending
    assert "the venue will confirm" in pending, pending
    assert "Never say it " in pending and " or confirmed." in pending, pending
    # The only "booked"/"moved"/"confirmed" left is the prohibition itself.
    told = pending.split(" Never say it ")[0].lower()
    assert "booked" not in told and "moved and" not in told and "confirmed" not in told, told
    assert "past tense" not in pending, pending

    # Positive control: the same record once Go reports it confirmed.
    done = _committed_content(
        action, {**record, "status": "confirmed"}, business_name="Bloom Hair Studio"
    )
    assert done.startswith(confirmed_lead), done
    assert "past tense" in done and "Never say" not in done, done


async def test_committed_content_control_a_record_in_utc_would_be_caught() -> None:
    """Positive control: the Brisbane-hour assertion above fails for the zone Go's hold used."""
    record = (await confirm("confirm_create")).model_dump(mode="json")
    wrong = _committed_content("create", {**record, "timezone": "UTC"})
    assert not re.search(r"\b(10|ten)\b", wrong), wrong


# --- release: delete_* -----------------------------------------------------------------------------


@pytest.mark.parametrize("name", ["delete_204", "delete_committed_409"])
async def test_release_returns_for_a_deleted_hold_and_for_one_already_committed(name: str) -> None:
    server = GoServer(release=name)

    assert await make_backend(server).release_hold(ALICE, GO_HOLD_ID) is None
    assert len(server.releases) == 1  # a count, not just "did not raise"


# --- reads: get_hold* ------------------------------------------------------------------------------


@pytest.mark.parametrize("name", ["get_hold", "get_hold_committed"])
def test_a_hold_read_parses_whatever_its_status_or_result(name: str) -> None:
    body = json.loads(load(name)["body"])

    hold = _parse_hold(body)

    assert hold.hold_id == body["hold_id"] and hold.service == CUT_NAME or hold.service
    assert hold.timezone == "Australia/Brisbane" and hold.business_name == "Bloom Hair Studio"
    assert ("result" in body) is (name == "get_hold_committed")  # control: the extra key was there


# --- refusals: err_* -------------------------------------------------------------------------------

ERR_NAMES = [n for n in FIXTURE_NAMES if n.startswith("err_")]


def error_of(name: str) -> dict[str, str]:
    parsed = json.loads(load(name)["body"])
    assert set(parsed) == {"error", "code"}
    return parsed  # type: ignore[no-any-return]


def leaks_go_text(message: str, detail: str) -> bool:
    return detail.lower() in message.lower()


async def drive_refusal(name: str) -> BackendError:
    """Send the fixture down the path it arrived on and return what the client raised."""
    route = route_of(name)
    if route == "propose":
        server = GoServer(propose=name)
        call: Any = PROPOSERS[proposal_action_of(name)](make_backend(server))
    elif route == "commit":
        call = make_backend(GoServer(confirm=name)).confirm_hold(ALICE, GO_HOLD_ID, KEY)
    else:
        call = make_backend(GoServer(release=name)).release_hold(ALICE, GO_HOLD_ID)
    with pytest.raises(BackendError) as raised:
        await call
    return raised.value


@pytest.mark.parametrize("name", ERR_NAMES)
async def test_a_go_refusal_maps_to_its_outcome_class_and_fixed_sentence(
    name: str, caplog: pytest.LogCaptureFixture
) -> None:
    error = error_of(name)
    code = error["code"]
    assert code in REFUSALS, f"{name}: Go sent {code!r}, which the refusal table does not define"
    outcome, sentence = REFUSALS[code]

    with caplog.at_level(logging.DEBUG):
        exc = await drive_refusal(name)

    assert type(exc) is outcome, (name, type(exc), outcome)
    assert exc.code == code
    assert str(exc) == sentence
    # INV-007: nothing Go wrote reaches the model, and nothing it wrote reaches a log line either.
    assert not leaks_go_text(str(exc), error["error"])
    assert not any(leaks_go_text(r.getMessage(), error["error"]) for r in caplog.records)
    # Bug-class codes (our request was wrong) log at ERROR; no other refusal does.
    errors = [r for r in caplog.records if r.levelno >= logging.ERROR]
    assert bool(errors) is (code in BUG_CLASS_CODES), (name, [r.getMessage() for r in errors])
    if errors:
        assert code in errors[0].getMessage()


def test_the_leak_check_catches_a_message_built_with_the_go_text() -> None:
    """Positive control for the per-fixture check above, over every fixture's real text."""
    for name in ERR_NAMES:
        detail = error_of(name)["error"]
        assert leaks_go_text(f"the booking system said: {detail}", detail), name
        assert not leaks_go_text(REFUSALS[error_of(name)["code"]][1], detail), name


def test_no_go_error_text_is_a_fixed_sentence_by_accident() -> None:
    """Every Go message is distinct from our sentence, or the leak check above proves nothing."""
    for name in ERR_NAMES:
        assert error_of(name)["error"] != REFUSALS[error_of(name)["code"]][1], name


@pytest.mark.parametrize(
    ("name", "outcome"),
    [
        ("err_slot_taken", SlotTaken),
        ("err_slot_unavailable", SlotTaken),
        ("err_hold_expired_410", HoldExpired),
        ("err_hold_released_410", HoldExpired),
        ("err_hold_not_found", HoldExpired),
        ("err_hold_already_committed_confirm", CommitOutcomeUnknown),
    ],
)
async def test_the_refusals_the_graph_branches_on_arrive_as_their_own_class(
    name: str, outcome: type[BackendError]
) -> None:
    assert type(await drive_refusal(name)) is outcome


async def test_no_go_refusal_is_the_route_not_available_fallback() -> None:
    """The 404s (booking_not_found, business_not_bookable, hold_not_found) carry a code."""
    for name in ERR_NAMES:
        assert (await drive_refusal(name)).code != ROUTE_NOT_AVAILABLE_CODE, name


# --- through the real graph ------------------------------------------------------------------------


class ScriptedModel:
    def __init__(self, responses: list[AIMessage]) -> None:
        self._responses = list(responses)

    async def ainvoke(self, messages: Any, config: Any = None, **kwargs: Any) -> AIMessage:
        return self._responses.pop(0) if self._responses else AIMessage(content="Anything else?")


async def run_graph(
    thread: str, server: GoServer, call: dict[str, Any]
) -> tuple[GoServer, list[Any]]:
    backend = make_backend(server)
    config = {
        "configurable": {
            PRINCIPAL_CONFIG_KEY: ALICE,
            "thread_id": thread,
            LOCATION_CONFIG_KEY: (-27.4698, 153.0251),
        }
    }
    handles = await get_handle_store().substitute(
        conversation_id_of(config), {"business_id": BLOOM, "location_id": VALLEY}
    )
    args = {
        k: handles.get(k, v) if k in ("business_id", "location_id") else v
        for k, v in call["args"].items()
    }
    call = {**call, "args": args}
    model = ScriptedModel([AIMessage(content="", tool_calls=[call]), AIMessage(content="Done.")])
    graph = build_graph(backend, checkpointer=InMemorySaver(), model_factory=lambda t, tools: model)
    paused = await graph.ainvoke(
        {"messages": caller_picked(call), "pending_confirmation": None}, config=config
    )
    assert "__interrupt__" in paused, [str(m.content) for m in paused["messages"]]
    resumed = await graph.ainvoke(Command(resume={"confirmed": True}), config=config)
    assert "__interrupt__" not in resumed
    return server, list(resumed["messages"])


CREATE_CALL = {
    "name": "hold_create_booking",
    "args": {
        "business_id": BLOOM,
        "service": "Balayage",
        "staff_name": "Liam Chen",
        "start_at": START.isoformat(),
        "location_id": VALLEY,
    },
    "id": "call_hold_1",
    "type": "tool_call",
}
WAITLIST_CALL = {
    "name": "hold_join_waitlist",
    "args": {
        "business_id": BLOOM,
        "service": CUT_NAME,
        "staff_name": "Mia Thompson",
        "preferred_from": datetime(2026, 10, 8, 10, 0, tzinfo=BNE).isoformat(),
        "preferred_until": datetime(2026, 10, 8, 12, 0, tzinfo=BNE).isoformat(),
        "location_id": VALLEY,
    },
    "id": "call_hold_1",
    "type": "tool_call",
}


def reply_of(messages: list[Any]) -> ToolMessage:
    return next(
        m for m in messages if isinstance(m, ToolMessage) and m.tool_call_id == "call_hold_1"
    )


async def test_a_waitlist_commit_through_the_graph_names_the_service_the_caller_agreed_to() -> None:
    server = GoServer(propose="create_hold_join_waitlist", confirm="confirm_join_waitlist")

    _, messages = await run_graph("go-contract:waitlist", server, WAITLIST_CALL)

    reply = reply_of(messages)
    assert str(reply.content).startswith("Added to the waitlist: ")
    assert CUT_NAME in str(reply.content) and "Bloom Hair Studio" in str(reply.content)
    assert reply.artifact["service"] == CUT_NAME  # filled from the hold: Go's entry has no names
    assert reply.artifact["status"] == "waiting"


async def test_a_create_commit_through_the_graph_reads_back_requested_with_no_identifier() -> None:
    server = GoServer(propose="create_hold_create", confirm="confirm_create")

    _, messages = await run_graph("go-contract:create", server, CREATE_CALL)

    reply = reply_of(messages)
    # Go left it pending (status 1): a request the venue will confirm, never "booked".
    assert str(reply.content).startswith("Requested: ")
    assert "the venue will confirm it" in str(reply.content)
    assert "5RX64332" not in str(reply.content) and reply.artifact["booking_ref"]
    assert server.releases == []


async def test_hold_already_committed_on_confirm_is_unknown_and_the_graph_does_not_release() -> (
    None
):
    server = GoServer(propose="create_hold_create", confirm="err_hold_already_committed_confirm")

    _, messages = await run_graph("go-contract:committed", server, CREATE_CALL)

    reply = reply_of(messages)
    assert "outcome is unknown" in str(reply.content) and "my_bookings" in str(reply.content)
    assert server.releases == []  # a commit that may have landed is never released
    assert len([r for r in server.requests if r.url.path.endswith("/confirm")]) == 1  # no retry
    assert error_of("err_hold_already_committed_confirm")["error"] not in str(reply.content)


async def test_a_slot_taken_on_confirm_through_the_graph_says_nothing_was_booked_and_releases() -> (
    None
):
    server = GoServer(propose="create_hold_create", confirm="err_slot_taken", release="delete_204")

    _, messages = await run_graph("go-contract:slot-taken", server, CREATE_CALL)

    reply = reply_of(messages)
    assert str(reply.content).startswith("Nothing was booked.")
    assert error_of("err_slot_taken")["error"] not in str(reply.content)
    assert len(server.releases) == 1


def test_waitlist_status_numbers_are_go_s_waitlist_go_iota() -> None:
    """Go's ``WaitlistStatus`` (waitlist.go:19-32): 1 waiting, 2 expired, 3 left, 4 booked."""
    assert json.loads(load("confirm_join_waitlist")["body"])["waitlist_entry"]["status"] == 1
    assert [s.value for s in WaitlistStatus] == [1, 2, 3, 4]
    assert [s.name for s in WaitlistStatus] == ["WAITING", "EXPIRED", "LEFT", "BOOKED"]
