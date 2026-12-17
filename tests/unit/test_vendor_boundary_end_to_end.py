"""T-6/#109 — TC-044, TC-045, TC-046, TC-047, TC-051, TC-054.

The proof that the vendor boundary the other T-5/T-7 tasks built actually holds end to end, not
just at the single-record unit tests those tasks already wrote (``test_handle_substitution.py``,
``test_handle_gate_and_replay.py``, ``test_staff_name_exposure.py``, which this file does not
duplicate). Runs a realistic multi-turn, booking-shaped conversation through the REAL graph
(``build_graph``) plus the REAL ``/v1/voice/context`` HTTP endpoint, captures everything ever
shown to the (scripted) vendor model, and checks it with the enumerated detector in
``vendor_boundary_detector.py`` rather than a fourth ad-hoc grep.

Every absence assertion here (TC-044, TC-046, TC-051) carries a positive control (TC-045, TC-047)
proving the SAME detector call would have caught the leak it claims is absent — this repo's own
recorded lesson (a green absence test whose code path is never reached proves nothing).
"""

from __future__ import annotations

import base64
import json
from datetime import UTC, datetime
from typing import Any

from fastapi.testclient import TestClient
from langchain_core.messages import AIMessage
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.types import Command

from concierge.api import create_app
from concierge.brain.graph import build_graph
from concierge.config import LOCATION_CONFIG_KEY
from concierge.tools.backend import StubBackend
from concierge.tools.capabilities import idempotency_key
from concierge.tools.principal import PRINCIPAL_CONFIG_KEY, Principal

from ._caller_picked import caller_picked
from .vendor_boundary_detector import (
    assert_no_credential_reached_the_vendor,
    assert_no_identifier_reached_the_vendor,
    identifier_values,
)

NOW = datetime(2026, 7, 17, 12, 0, tzinfo=UTC)
SLOT = datetime(2026, 7, 20, 15, 0, tzinfo=UTC)

USER = Principal(user_id="u1")

SEARCH_CALL = {
    "name": "search_providers",
    "args": {"query": ""},
    "id": "call_search_1",
    "type": "tool_call",
}


class RecordingModel:
    """Stands in for the vendor (Bedrock/Mantle/etc). Every messages payload it is ever asked to
    see is captured — the exact vendor-bound corpus TC-044/TC-051's detector runs over.
    """

    def __init__(self, responses: list[AIMessage]) -> None:
        self._responses = list(responses)
        self.seen_messages: list[Any] = []

    async def ainvoke(self, messages: Any, config: Any = None, **kwargs: Any) -> AIMessage:
        self.seen_messages.append(messages)
        if self._responses:
            return self._responses.pop(0)
        return AIMessage(content="Anything else I can help with?")

    @property
    def vendor_payload(self) -> str:
        """The ACTUAL wire-crossing surface, not ``str(seen_messages)``.

        A LangChain ``BaseMessage`` carries fields (``artifact`` on a ``ToolMessage``, notably)
        that are LangChain-local bookkeeping and are never serialised onto a real Converse/OpenAI
        API request — only ``content`` (and an ``AIMessage``'s ``tool_calls``) crosses the vendor
        boundary. ``str(seen_messages)`` over-collects (a message's Python ``repr`` includes every
        field, ``artifact`` included) and would make a real ``.content``-only leak indistinguishable
        from a false positive on ``.artifact``, which every other test in this suite
        (``test_handle_gate_and_replay.py``) never triggers only because none of ITS ToolMessages
        happen to carry one — this property is the correct, general fix rather than one more
        scenario getting lucky.
        """
        parts: list[str] = []
        for turn in self.seen_messages:
            for message in turn:
                content = getattr(message, "content", "")
                parts.append(str(content))
                tool_calls = getattr(message, "tool_calls", None)
                if tool_calls:
                    parts.append(str(tool_calls))
        return "\n".join(parts)


CALLER_POSITION = (-27.4698, 153.0251)


def _config(thread: str) -> dict:
    # A located caller: a search with no name needs somewhere to search around, and one with
    # neither a position nor an area is refused before anything is sent.
    return {
        "configurable": {
            PRINCIPAL_CONFIG_KEY: USER,
            "thread_id": thread,
            LOCATION_CONFIG_KEY: CALLER_POSITION,
        }
    }


def _hold_call(business_id: str, location_id: str) -> dict:
    return {
        "name": "hold_create_booking",
        "args": {
            "business_id": business_id,
            "service": "Men's Haircut",
            "staff_name": "Geoffrey",
            "start_at": SLOT.isoformat(),
            "location_id": location_id,
        },
        "id": "call_hold_1",
        "type": "tool_call",
    }


async def _run_full_booking_conversation(model: RecordingModel, backend: StubBackend, thread: str):
    """search -> hold -> confirm, driven exactly the way a real caller's turns would arrive.

    Returns the committed ``Booking`` for ``USER`` — read back through ``my_bookings`` (scoped to
    the caller) rather than reaching into ``backend._committed`` directly, because that dict's
    FIRST key is the stub's own seeded foreign booking (``StubBackend.__init__``'s
    ``"seed:SQ_0999"``, owned by someone else) — ``next(iter(...))`` over it would silently grab
    the wrong record and every identifier assertion downstream would be checking the seed instead
    of what this conversation actually booked.
    """
    config = _config(thread)
    graph = build_graph(backend, checkpointer=InMemorySaver(), model_factory=lambda t, tools: model)

    result = await graph.ainvoke({"messages": [], "pending_confirmation": None}, config=config)
    search_reply = next(
        m for m in result["messages"] if getattr(m, "tool_call_id", None) == "call_search_1"
    )
    providers = json.loads(search_reply.content)
    biz_handle, loc_handle = providers[0]["business_id"], providers[0]["location_id"]

    hold_call = _hold_call(biz_handle, loc_handle)
    model._responses.append(AIMessage(content="", tool_calls=[hold_call]))
    result = await graph.ainvoke(
        {"messages": caller_picked(hold_call), "pending_confirmation": None}, config=config
    )
    assert "__interrupt__" in result, "expected the gate to hold for confirmation"

    model._responses.append(AIMessage(content="Booked!"))
    resumed = await graph.ainvoke(Command(resume={"confirmed": True}), config=config)
    assert "__interrupt__" not in resumed, "expected the yes to commit"

    bookings = await backend.my_bookings(USER)
    assert len(bookings) == 1, "expected exactly this conversation's booking to be committed"
    return graph, bookings[0]


def _jwt(sub: str) -> str:
    def b64(d: dict) -> str:
        return base64.urlsafe_b64encode(json.dumps(d).encode()).decode().rstrip("=")

    return f"{b64({'alg': 'none', 'typ': 'JWT'})}.{b64({'sub': sub})}.sig"


# --- TC-044 / TC-045 (INV-003) -------------------------------------------------------------------


async def test_tc044_full_booking_conversation_including_voice_seed_reaches_no_identifier() -> None:
    """TC-044/INV-003: drive search -> hold -> confirm through the real graph, THEN pull the
    voice-preload seed (FR-021c, #110) for the booking that conversation just committed, and prove
    the enumerated detector finds none of the real identifiers anywhere in either vendor-bound
    surface.
    """
    backend = StubBackend(now=NOW)
    model = RecordingModel([AIMessage(content="", tool_calls=[SEARCH_CALL])])

    _, real_booking = await _run_full_booking_conversation(model, backend, "u1:tc044")

    # The voice-preload seed (a second vendor-bound door onto the SAME booking, per #110): drive
    # it through the real HTTP endpoint, not by calling the handler function directly.
    context_client = TestClient(create_app(backend=backend))
    context_resp = context_client.get(
        "/v1/voice/context", headers={"Authorization": f"Bearer {_jwt('u1')}"}
    )
    assert context_resp.status_code == 200
    assert context_resp.json()["bookings"], "expected the just-committed booking in the preload"

    vendor_payload = model.vendor_payload + json.dumps(context_resp.json())

    assert_no_identifier_reached_the_vendor(vendor_payload, real_booking)
    # The specific identifiers this scenario is known to have minted, named explicitly so a
    # regression in the detector's own field coverage cannot hide behind "nothing matched by luck".
    assert "biz_salon_1" not in vendor_payload
    assert "loc_bne_valley" not in vendor_payload
    assert real_booking.booking_ref not in vendor_payload


def test_tc045_positive_control_the_detector_catches_an_injected_identifier() -> None:
    """TC-045: prove TC-044's detector call would have caught a leak, by handing it a payload that
    DOES contain a real identifier value and showing the same assertion fails.
    """
    from concierge.tools.contracts import Booking, BookingStatus

    leaking_booking = Booking(
        booking_ref="SQ_LEAK",
        business_id="biz_leak",
        location_id="loc_leak",
        timezone="Australia/Brisbane",
        service="Men's Haircut",
        staff_name="Geoffrey",
        start_at=SLOT,
        end_at=SLOT,
        status=BookingStatus.CONFIRMED,
    )
    poisoned_vendor_payload = f"the model was shown business_id={leaking_booking.business_id!r}"

    try:
        assert_no_identifier_reached_the_vendor(poisoned_vendor_payload, leaking_booking)
    except AssertionError:
        pass
    else:
        raise AssertionError(
            "positive control failed — the detector did not catch an identifier it was handed"
        )


# --- TC-046 / TC-047 (INV-004) -------------------------------------------------------------------


async def test_tc046_a_turn_carrying_both_tokens_sends_no_credential_to_the_vendor() -> None:
    """TC-046/INV-004: a caller carrying BOTH a delegation-scoped ``access_token`` (the user-scoped
    bearer forwarded to the backend) and this process's own configured provider credentials, run
    through a real booking turn — no credential value appears anywhere the vendor was shown.

    ``Principal`` travels out-of-band in ``RunnableConfig["configurable"]`` (never an LLM
    argument — see ``tools/principal.py`` and ``test_pii_egress_invariants.py``'s TC-015), so this
    is a positive proof the vendor payload is clean by construction, not a hedge against a change
    nobody made.
    """
    user_with_token = Principal(user_id="u1", access_token="secret-user-bearer-do-not-leak")  # noqa: S106
    backend = StubBackend(now=NOW)
    model = RecordingModel([AIMessage(content="", tool_calls=[SEARCH_CALL])])
    config = {
        "configurable": {
            PRINCIPAL_CONFIG_KEY: user_with_token,
            "thread_id": "u1:tc046",
            LOCATION_CONFIG_KEY: CALLER_POSITION,
        }
    }
    graph = build_graph(backend, checkpointer=InMemorySaver(), model_factory=lambda t, tools: model)

    result = await graph.ainvoke({"messages": [], "pending_confirmation": None}, config=config)
    search_reply = next(
        m for m in result["messages"] if getattr(m, "tool_call_id", None) == "call_search_1"
    )
    providers = json.loads(search_reply.content)
    biz_handle, loc_handle = providers[0]["business_id"], providers[0]["location_id"]

    hold_call = _hold_call(biz_handle, loc_handle)
    model._responses.append(AIMessage(content="", tool_calls=[hold_call]))
    result = await graph.ainvoke(
        {"messages": caller_picked(hold_call), "pending_confirmation": None}, config=config
    )
    assert "__interrupt__" in result

    model._responses.append(AIMessage(content="Booked!"))
    resumed = await graph.ainvoke(Command(resume={"confirmed": True}), config=config)
    assert "__interrupt__" not in resumed

    vendor_payload = model.vendor_payload
    assert_no_credential_reached_the_vendor(vendor_payload, user_with_token.access_token)
    assert "secret-user-bearer-do-not-leak" not in vendor_payload


def test_tc047_positive_control_the_credential_detector_catches_an_injected_credential() -> None:
    """TC-047: prove TC-046's credential detector would have caught a leak, by handing it a
    payload that DOES contain a credential value.
    """
    poisoned_vendor_payload = "Authorization: Bearer secret-user-bearer-do-not-leak"

    try:
        assert_no_credential_reached_the_vendor(
            poisoned_vendor_payload, "secret-user-bearer-do-not-leak"
        )
    except AssertionError:
        pass
    else:
        raise AssertionError(
            "positive control failed — the credential detector did not catch a credential it "
            "was handed"
        )


def test_every_credential_the_detector_reads_is_a_real_settings_field() -> None:
    """The detector reads each credential with ``getattr(settings, name, None)``, so a name no
    ``Settings`` field binds contributes nothing and checks nothing, silently. That is how
    ``elevenlabs_api_key`` outlived its field when the cascade (ADR-0012) was removed on
    2026-10-12; a renamed or removed secret must fail here instead."""
    from concierge.config import Settings

    from .vendor_boundary_detector import _CREDENTIAL_SETTINGS_FIELDS

    assert _CREDENTIAL_SETTINGS_FIELDS, "the detector reads no credential at all"
    assert [n for n in _CREDENTIAL_SETTINGS_FIELDS if n not in Settings.model_fields] == []


# --- TC-051 (SC-003) ------------------------------------------------------------------------------


async def test_tc051_enumerated_detector_finds_no_identifier_across_the_whole_conversation() -> (
    None
):
    """SC-003: restated over EVERY value the enumerated identifier list names
    (``IDENTIFIER_FIELDS``), not just the two spot-checked in TC-044, across the full
    search -> hold -> confirm conversation — the multi-turn shape SC-003's own wording asks for
    ("across a full booking-shaped conversation") rather than a single tool call.
    """
    backend = StubBackend(now=NOW)
    model = RecordingModel([AIMessage(content="", tool_calls=[SEARCH_CALL])])

    _, committed_booking = await _run_full_booking_conversation(model, backend, "u1:tc051")

    vendor_payload = model.vendor_payload

    # Reuse the SAME enumerated set the outbound substitution seam reads (IDENTIFIER_FIELDS) via
    # identifier_values(), rather than hand-picking which fields to check.
    real_values = identifier_values(committed_booking)
    assert real_values, "the scenario must actually mint identifier values, or this proves nothing"
    assert_no_identifier_reached_the_vendor(vendor_payload, committed_booking)


# --- TC-054 (SC-007) ------------------------------------------------------------------------------


async def test_tc054_the_gate_commits_the_same_booking_with_and_without_handles() -> None:
    """SC-007: the confirmation gate commits the same booking whether the model supplies the hold
    call with handles in force (the normal path: it only ever sees handles from a prior read) or
    with raw identifiers directly (the without-handles path arbiter-preserved by
    ``resolve_identifier_args`` treating only ``h_``-prefixed values as handles — see
    ``tools/handles.py``'s own docstring on why the strict alternative made this criterion
    unsatisfiable).

    ``idempotency_key(thread_id, hold_id)`` is exercised twice, on two distinct threads, and pinned
    to still be a pure function of its inputs — required for a same-thread retry to hit the
    backend's own idempotent-replay path (INV-006) rather than double-booking, though that replay
    itself is proven elsewhere (``test_handle_gate_and_replay.py``'s TC-031).
    """
    backend_with_handles = StubBackend(now=NOW)
    model_with_handles = RecordingModel([AIMessage(content="", tool_calls=[SEARCH_CALL])])
    _, booking_with_handles = await _run_full_booking_conversation(
        model_with_handles, backend_with_handles, "u1:tc054-a"
    )

    # Without handles: the model supplies the RAW identifiers directly, skipping the search turn
    # that would have minted handles at all — the path SC-007 requires stay reachable.
    backend_without_handles = StubBackend(now=NOW)
    model_without_handles = RecordingModel(
        [AIMessage(content="", tool_calls=[_hold_call("biz_salon_1", "loc_bne_valley")])]
    )
    thread_b = "u1:tc054-b"
    config_b = _config(thread_b)
    graph_b = build_graph(
        backend_without_handles,
        checkpointer=InMemorySaver(),
        model_factory=lambda t, tools: model_without_handles,
    )
    result = await graph_b.ainvoke(
        {
            "messages": caller_picked(_hold_call("biz_salon_1", "loc_bne_valley")),
            "pending_confirmation": None,
        },
        config=config_b,
    )
    assert "__interrupt__" in result, "expected the gate to hold even with raw identifiers"

    model_without_handles._responses.append(AIMessage(content="Booked!"))
    resumed = await graph_b.ainvoke(Command(resume={"confirmed": True}), config=config_b)
    assert "__interrupt__" not in resumed

    without_handles_bookings = await backend_without_handles.my_bookings(USER)
    assert len(without_handles_bookings) == 1
    booking_without_handles = without_handles_bookings[0]

    # Same booking shape, modulo the fields that are legitimately per-hold (booking_ref, the
    # backend-assigned idempotency-keyed identity) — everything the CALLER specified must match.
    assert booking_with_handles.business_id == booking_without_handles.business_id
    assert booking_with_handles.location_id == booking_without_handles.location_id
    assert booking_with_handles.service == booking_without_handles.service
    assert booking_with_handles.staff_name == booking_without_handles.staff_name
    assert booking_with_handles.start_at == booking_without_handles.start_at
    assert booking_with_handles.end_at == booking_without_handles.end_at
    assert booking_with_handles.status == booking_without_handles.status

    # idempotency_key stability (SC-007's own named requirement): a pure function of its inputs,
    # same output on repeat, different threads producing different keys for the same hold id shape.
    key_a1 = idempotency_key(thread_b, "hold_0001")
    key_a2 = idempotency_key(thread_b, "hold_0001")
    assert key_a1 == key_a2, "idempotency_key must be a pure function of (thread_id, hold_id)"
    key_other_thread = idempotency_key("some-other-thread", "hold_0001")
    assert key_other_thread != key_a1, "different threads must not collide on the same hold_id"
