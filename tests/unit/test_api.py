"""``POST /v1/chat`` end-to-end over real HTTP + SSE — no AWS (scripted model factory).

Uses ``create_app(graph=...)`` to inject a graph built over a scripted model, skipping ``lifespan``
entirely. This is the layer the earlier scaffold never exercised: auth, the SSE event sequence, the
hold → confirm → commit round trip, and the error path.
"""

from __future__ import annotations

import base64
import json
from datetime import UTC, datetime
from typing import Any

import pytest
from fastapi.testclient import TestClient
from langchain_core.messages import AIMessage
from langgraph.checkpoint.memory import InMemorySaver

from concierge.api import create_app
from concierge.brain.graph import build_graph
from concierge.tools.backend import StubBackend

from ._a2ui import CAPS, book, card_kinds

NOW = datetime(2026, 7, 17, 12, 0, tzinfo=UTC)
SLOT = datetime(2026, 7, 17, 15, 0, tzinfo=UTC)

HOLD_CALL = {
    "name": "hold_create_booking",
    "args": {
        "business_id": "biz_salon_1",
        # A service the stub's catalog actually lists. The backend refuses one a business does
        # not sell (see StubBackend._resolve_service), so a placeholder name would fail the hold
        # here for a reason that has nothing to do with what these tests are about.
        "service": "Men's Haircut",
        "staff_name": "Geoffrey",
        "start_at": SLOT.isoformat(),
        # biz_salon_1 spans two locations (Brisbane + Dubai); these tests are not about location
        # disambiguation, so pin the one they have always implicitly meant.
        "location_id": "loc_bne_valley",
    },
    "id": "call_hold_1",
    "type": "tool_call",
}
READ_CALL = {
    "name": "search_providers",
    "args": {"query": ""},
    "id": "call_read_1",
    "type": "tool_call",
}


class ScriptedModel:
    def __init__(self, responses: list[AIMessage]) -> None:
        self._responses = list(responses)

    async def ainvoke(self, messages: Any, config: Any = None, **kwargs: Any) -> AIMessage:
        if self._responses:
            return self._responses.pop(0)
        return AIMessage(content="Anything else?")


def _client(responses: list[AIMessage]) -> TestClient:
    model = ScriptedModel(responses)
    graph = build_graph(
        StubBackend(now=NOW),
        checkpointer=InMemorySaver(),
        model_factory=lambda tier, tools: model,
    )
    return TestClient(create_app(graph=graph))


def _jwt(sub: str = "u1") -> str:
    def b64(d: dict) -> str:
        return base64.urlsafe_b64encode(json.dumps(d).encode()).decode().rstrip("=")

    return f"{b64({'alg': 'none', 'typ': 'JWT'})}.{b64({'sub': sub})}.sig"


def _events(client: TestClient, headers: dict, body: dict) -> list[tuple[str, dict]]:
    """Collect (event, parsed-data) pairs from an SSE response."""
    out: list[tuple[str, dict]] = []
    # An app that draws the catalog, unless the test says otherwise (`concierge-agent-ui` FR-003).
    body = {"a2ui_capabilities": CAPS, **body}
    with client.stream("POST", "/v1/chat", headers=headers, json=body) as resp:
        assert resp.status_code == 200
        event = None
        for line in resp.iter_lines():
            if not line:
                continue
            if line.startswith("event:"):
                event = line.split(":", 1)[1].strip()
            elif line.startswith("data:") and event:
                out.append((event, json.loads(line.split(":", 1)[1].strip())))
                event = None
    return out


def test_missing_bearer_is_401() -> None:
    client = _client([AIMessage(content="hi")])
    resp = client.post("/v1/chat", json={"session_id": "s1", "message": "hi"})
    assert resp.status_code == 401


def test_malformed_bearer_is_401() -> None:
    client = _client([AIMessage(content="hi")])
    resp = client.post(
        "/v1/chat",
        headers={"Authorization": "Bearer not-a-jwt"},
        json={"session_id": "s1", "message": "hi"},
    )
    assert resp.status_code == 401


@pytest.mark.parametrize(
    "body",
    [
        {"session_id": "s1"},  # neither message nor a2ui_action
        {"session_id": "s1", "message": "hi", "a2ui_action": book("h1")},  # both
        {"session_id": "s1", "confirm": {"confirmed": True}},  # the old tap field (FR-040)
    ],
)
def test_ambiguous_turn_is_400(body: dict) -> None:
    client = _client([AIMessage(content="hi")])
    resp = client.post("/v1/chat", headers={"Authorization": f"Bearer {_jwt()}"}, json=body)
    assert resp.status_code == 400


def test_read_turn_streams_a_venue_list_card() -> None:
    client = _client(
        [
            AIMessage(content="", tool_calls=[READ_CALL]),
            AIMessage(content="Found two salons for you."),
        ]
    )
    events = _events(
        client,
        # A located caller: a search with no name and nowhere to search around is refused.
        {"Authorization": f"Bearer {_jwt()}", "X-User-Location": "-27.4698,153.0251"},
        {"session_id": "s1", "message": "find me a salon"},
    )

    kinds = [e for e, _ in events]
    assert "tool_activity" in kinds
    actions = [d for e, d in events if e == "action"]
    assert "VenueList" in card_kinds(actions)
    assert kinds[-1] == "done"
    assert "confirm" not in kinds  # a read turn must never pause the gate


def test_hold_confirm_commit_round_trip() -> None:
    """The full write path over real HTTP: propose -> confirm event -> Book tap -> summary card."""
    client = _client([AIMessage(content="", tool_calls=[HOLD_CALL])])
    headers = {"Authorization": f"Bearer {_jwt()}"}

    propose = _events(
        client, headers, {"session_id": "s-book", "message": "book a Men's Haircut at 3pm"}
    )
    kinds = [e for e, _ in propose]
    assert "confirm" in kinds
    confirm_payload = next(d for e, d in propose if e == "confirm")
    assert confirm_payload["type"] == "confirm_booking"
    assert "Geoffrey" in confirm_payload["summary"]
    assert confirm_payload["hold_id"]

    hold = confirm_payload["hold_id"]
    resume = _events(client, headers, {"session_id": "s-book", "a2ui_action": book(hold)})
    actions = [d for e, d in resume if e == "action"]
    assert card_kinds(actions) == ["BookingSummary"], f"expected a booking summary, got: {resume}"


def test_typed_yes_resumes_a_pending_gate_instead_of_starting_fresh() -> None:
    """Regression: a plain typed 'yes' while a hold is pending must resume it, not bypass it.

    Before the fix, ``_stream_turn`` only resumed via ``Command`` when ``confirm`` was set, so a
    typed "yes" sent as ``message`` started a brand-new super-step and silently stranded the hold —
    it was never released and never committed.
    """
    client = _client([AIMessage(content="", tool_calls=[HOLD_CALL])])
    headers = {"Authorization": f"Bearer {_jwt()}"}

    propose = _events(
        client, headers, {"session_id": "s-typed", "message": "book a Men's Haircut at 3pm"}
    )
    assert any(e == "confirm" for e, _ in propose)

    resume = _events(client, headers, {"session_id": "s-typed", "message": "yes"})
    actions = [d for e, d in resume if e == "action"]
    assert "BookingSummary" in card_kinds(actions), (
        f"typed 'yes' did not commit the pending hold: {resume}"
    )


INTERRUPTED = {"X-Previous-Turn-Interrupted": "true"}


def test_an_interrupted_turn_restates_the_gate_instead_of_committing_it() -> None:
    """A spoken yes cannot resume a gate the user may never have heard (A1b).

    Barge-in cancels the turn client-side, but the hold and the interrupt are already durable
    server-side — so the utterance that CAUSED the interruption is the one that would otherwise
    resume the gate. "yeah"/"sure" are the commonest things to say over someone still talking.
    """
    client = _client([AIMessage(content="", tool_calls=[HOLD_CALL])])
    headers = {"Authorization": f"Bearer {_jwt()}"}

    propose = _events(
        client, headers, {"session_id": "s-barge", "message": "book a Men's Haircut at 3pm"}
    )
    proposed = next(d for e, d in propose if e == "confirm")

    resume = _events(client, headers | INTERRUPTED, {"session_id": "s-barge", "message": "yeah"})
    actions = [d for e, d in resume if e == "action"]
    assert "BookingSummary" not in card_kinds(actions), (
        f"an interrupted turn committed the held booking: {resume}"
    )

    # The gate is re-stated verbatim rather than silently dropped — the same hold, so nothing was
    # released and the user hears the action in full before answering.
    restated = next(d for e, d in resume if e == "confirm")
    assert restated == proposed

    # And it is still answerable: the very next (uninterrupted) yes commits.
    committed = _events(client, headers, {"session_id": "s-barge", "message": "yes"})
    assert "BookingSummary" in card_kinds([a for e, a in committed if e == "action"]), (
        f"the re-stated gate could not be answered: {committed}"
    )


def test_a_tapped_confirm_commits_even_after_an_interrupted_turn() -> None:
    """A tap proves the user saw the action, so an interrupted turn says nothing about intent.

    Withholding it would strand the one affordance built to resolve the gate unambiguously.
    """
    client = _client([AIMessage(content="", tool_calls=[HOLD_CALL])])
    headers = {"Authorization": f"Bearer {_jwt()}"}

    propose = _events(
        client, headers, {"session_id": "s-tap", "message": "book a Men's Haircut at 3pm"}
    )
    hold = next(d for e, d in propose if e == "confirm")["hold_id"]
    resume = _events(
        client, headers | INTERRUPTED, {"session_id": "s-tap", "a2ui_action": book(hold)}
    )

    actions = [d for e, d in resume if e == "action"]
    assert "BookingSummary" in card_kinds(actions), (
        f"a tapped confirm was withheld after an interrupted turn: {resume}"
    )


def test_the_text_path_is_unaffected_without_the_header() -> None:
    """No header means no change: the header can only ever make the service more cautious."""
    client = _client([AIMessage(content="", tool_calls=[HOLD_CALL])])
    headers = {"Authorization": f"Bearer {_jwt()}"}

    _events(client, headers, {"session_id": "s-plain", "message": "book a Men's Haircut at 3pm"})
    resume = _events(client, headers, {"session_id": "s-plain", "message": "yeah"})

    actions = [d for e, d in resume if e == "action"]
    assert "BookingSummary" in card_kinds(actions), (
        f"a normal spoken yes stopped committing: {resume}"
    )


def test_declining_over_http_releases_the_hold() -> None:
    client = _client([AIMessage(content="", tool_calls=[HOLD_CALL])])
    headers = {"Authorization": f"Bearer {_jwt()}"}

    propose = _events(
        client, headers, {"session_id": "s-decline", "message": "book a Men's Haircut at 3pm"}
    )
    hold = next(d for e, d in propose if e == "confirm")["hold_id"]
    resume = _events(
        client, headers, {"session_id": "s-decline", "a2ui_action": book(hold, confirmed=False)}
    )
    actions = [d for e, d in resume if e == "action"]
    assert "BookingSummary" not in card_kinds(actions)


def test_stale_confirm_tap_with_nothing_pending_does_not_crash() -> None:
    """A confirm tap that arrives after the gate already resolved (duplicate tap, slow client)
    must not crash the turn — LangGraph must tolerate a ``Command(resume=...)`` with no live
    interrupt on the thread, since the API always sends confirm through ``Command``.
    """
    client = _client([AIMessage(content="", tool_calls=[HOLD_CALL]), AIMessage(content="Booked!")])
    headers = {"Authorization": f"Bearer {_jwt()}"}

    propose = _events(
        client, headers, {"session_id": "s-stale", "message": "book a Men's Haircut at 3pm"}
    )
    hold = next(d for e, d in propose if e == "confirm")["hold_id"]
    _events(client, headers, {"session_id": "s-stale", "a2ui_action": book(hold)})

    # The gate is now resolved (committed). A second, stale Book tap for the same session.
    stale = _events(client, headers, {"session_id": "s-stale", "a2ui_action": book(hold)})
    assert stale, "a stale tap must still produce a response, not an unhandled exception"
    assert stale[-1][0] == "done", f"a stale tap must be a graceful no-op, got: {stale}"
    assert not any(e == "error" for e, _ in stale)
    # It answers nothing and its card comes down (`concierge-agent-ui` FR-021).
    assert card_kinds([d for e, d in stale if e == "action"]) == [f"deleteSurface:confirm-{hold}"]


def test_modality_header_voice_is_threaded_into_trace_metadata(monkeypatch: Any) -> None:
    """``X-Modality: voice`` must reach the existing ``trace_metadata`` call (FR-020/INV-011)."""
    import concierge.api as api_module

    calls: list[dict[str, Any]] = []
    original = api_module.trace_metadata

    def spy(**kwargs: Any) -> dict[str, Any]:
        calls.append(kwargs)
        return original(**kwargs)

    monkeypatch.setattr(api_module, "trace_metadata", spy)

    client = _client([AIMessage(content="hi")])
    _events(
        client,
        {"Authorization": f"Bearer {_jwt()}", "X-Modality": "voice"},
        {"session_id": "s-voice", "message": "hi"},
    )

    assert calls, "trace_metadata was never called"
    assert calls[-1]["modality"] == "voice"


def _system_prompt_seen_by_model(headers: dict) -> str:
    """Run one turn and return the system prompt the model actually received."""
    seen: list[Any] = []

    class Capturing(ScriptedModel):
        async def ainvoke(self, messages: Any, config: Any = None, **kwargs: Any) -> AIMessage:
            seen.append(messages)
            return await super().ainvoke(messages, config, **kwargs)

    model = Capturing([AIMessage(content="hi")])
    graph = build_graph(
        StubBackend(now=NOW),
        checkpointer=InMemorySaver(),
        model_factory=lambda tier, tools: model,
    )
    client = TestClient(create_app(graph=graph))
    _events(client, headers, {"session_id": "s-prompt", "message": "hi"})

    assert seen, "the model was never invoked"
    content = seen[0][0].content
    # Caching wraps the prompt in content blocks; either shape carries the same text.
    return content if isinstance(content, str) else content[0]["text"]


def test_voice_header_selects_the_spoken_register_in_the_real_prompt() -> None:
    """The header must change the prompt the MODEL sees, not merely a trace tag (FR-003).

    Asserted through the full API → graph → model path: a unit test of ``system_message`` alone
    would still pass if nobody threaded modality into the graph's config.
    """
    from concierge.brain.prompts import VOICE_REGISTER_PROMPT

    voice = _system_prompt_seen_by_model(
        {"Authorization": f"Bearer {_jwt()}", "X-Modality": "voice"}
    )
    text = _system_prompt_seen_by_model({"Authorization": f"Bearer {_jwt()}"})

    assert VOICE_REGISTER_PROMPT in voice
    assert VOICE_REGISTER_PROMPT not in text


def test_voice_prompt_never_drops_the_confirm_rule() -> None:
    """Claiming to be a voice client must not yield a laxer concierge (INV-005)."""
    voice = _system_prompt_seen_by_model(
        {"Authorization": f"Bearer {_jwt()}", "X-Modality": "voice"}
    )
    assert "two-phase" in voice
    # The gate's guarantee, asserted on substance rather than one phrase: the model is told the
    # system owns the confirmation, and that it holds no tool that books directly.
    assert "confirm" in voice
    assert "never have a tool that books directly" in voice


def test_no_modality_header_defaults_to_text(monkeypatch: Any) -> None:
    """Absent header must resolve to ``text`` — the non-breaking default for existing clients."""
    import concierge.api as api_module

    calls: list[dict[str, Any]] = []
    original = api_module.trace_metadata

    def spy(**kwargs: Any) -> dict[str, Any]:
        calls.append(kwargs)
        return original(**kwargs)

    monkeypatch.setattr(api_module, "trace_metadata", spy)

    client = _client([AIMessage(content="hi")])
    _events(
        client,
        {"Authorization": f"Bearer {_jwt()}"},
        {"session_id": "s-no-header", "message": "hi"},
    )

    assert calls, "trace_metadata was never called"
    assert calls[-1]["modality"] == "text"


def test_garbage_modality_header_falls_back_to_text(monkeypatch: Any) -> None:
    """An arbitrary caller-supplied value must never reach the trace tag verbatim."""
    import concierge.api as api_module

    calls: list[dict[str, Any]] = []
    original = api_module.trace_metadata

    def spy(**kwargs: Any) -> dict[str, Any]:
        calls.append(kwargs)
        return original(**kwargs)

    monkeypatch.setattr(api_module, "trace_metadata", spy)

    client = _client([AIMessage(content="hi")])
    _events(
        client,
        {"Authorization": f"Bearer {_jwt()}", "X-Modality": "pwned-by-caller"},
        {"session_id": "s-garbage", "message": "hi"},
    )

    assert calls, "trace_metadata was never called"
    assert calls[-1]["modality"] == "text"


def test_modality_header_is_case_and_whitespace_insensitive(monkeypatch: Any) -> None:
    """``' Voice '`` (mixed case, padded) still resolves to ``voice`` — a defensible normalisation."""
    import concierge.api as api_module

    calls: list[dict[str, Any]] = []
    original = api_module.trace_metadata

    def spy(**kwargs: Any) -> dict[str, Any]:
        calls.append(kwargs)
        return original(**kwargs)

    monkeypatch.setattr(api_module, "trace_metadata", spy)

    client = _client([AIMessage(content="hi")])
    _events(
        client,
        {"Authorization": f"Bearer {_jwt()}", "X-Modality": " Voice "},
        {"session_id": "s-case", "message": "hi"},
    )

    assert calls, "trace_metadata was never called"
    assert calls[-1]["modality"] == "voice"


def test_error_event_on_turn_failure() -> None:
    """A graph exception streams an ``error`` event rather than truncating with no explanation."""

    class Exploding:
        async def ainvoke(self, *a: Any, **k: Any) -> AIMessage:
            raise RuntimeError("boom")

    graph = build_graph(
        StubBackend(now=NOW),
        checkpointer=InMemorySaver(),
        model_factory=lambda tier, tools: Exploding(),
    )
    client = TestClient(create_app(graph=graph))

    events = _events(
        client,
        {"Authorization": f"Bearer {_jwt()}"},
        {"session_id": "s-err", "message": "hi"},
    )
    assert events, "an error event must still be emitted"
    assert events[-1][0] == "error"


def test_a_checkpoint_read_that_fails_before_the_graph_runs_still_ends_in_an_error_event(
    caplog: pytest.LogCaptureFixture,
) -> None:
    """2026-10-08: a voice delegation's stream dropped 69ms in — ``incomplete chunked read``, what
    an exception escaping this stream before its first event looks like to the client — and the
    brain logged nothing. The checkpoint read ran before the turn's guard. Now it is inside it."""
    import logging

    class UnreachableCheckpoint(InMemorySaver):
        async def aget_tuple(self, config: Any) -> Any:
            raise ConnectionError("Connection closed by server.")

    graph = build_graph(
        StubBackend(now=NOW),
        checkpointer=UnreachableCheckpoint(),
        model_factory=lambda tier, tools: ScriptedModel([]),
    )
    client = TestClient(create_app(graph=graph))

    with caplog.at_level(logging.ERROR, logger="concierge.api"):
        events = _events(
            client,
            {"Authorization": f"Bearer {_jwt()}", "X-Modality": "voice"},
            {"session_id": "s-cold-redis", "message": "a haircut in London, UK"},
        )

    assert events == [("error", {"message": "the concierge hit an error on this turn"})]
    failures = [r for r in caplog.records if r.getMessage().startswith("turn failed")]
    assert len(failures) == 1
    assert failures[0].exc_info is not None
    assert "Connection closed by server." in str(failures[0].exc_info[1])


# --- The location hint: header -> configurable, end to end through the real endpoint -------------


def _configurable_for(headers: dict[str, str]) -> dict[str, Any]:
    """Drive a real turn and return the ``configurable`` dict the graph was actually invoked with.

    Spying on the graph rather than on a helper is deliberate: it is the only way to prove the
    value survives the whole endpoint — header parsing, the ``chat`` signature, and ``_stream_turn``
    — rather than that a parser works in isolation.
    """
    model = ScriptedModel([AIMessage(content="hi")])
    graph = build_graph(
        StubBackend(now=NOW),
        checkpointer=InMemorySaver(),
        model_factory=lambda tier, tools: model,
    )

    seen: list[dict[str, Any]] = []
    original = graph.astream

    def spy(*args: Any, **kwargs: Any) -> Any:
        config = kwargs.get("config") or (args[1] if len(args) > 1 else None)
        if isinstance(config, dict):
            seen.append(config.get("configurable", {}))
        return original(*args, **kwargs)

    graph.astream = spy  # type: ignore[method-assign]

    client = TestClient(create_app(graph=graph))
    _events(client, headers, {"session_id": "s-loc", "message": "find me a barber"})

    assert seen, "the graph was never invoked, so nothing was threaded into it"
    return seen[0]


def test_a_valid_location_header_reaches_the_graph_config() -> None:
    from concierge.config import LOCATION_CONFIG_KEY

    configurable = _configurable_for(
        {
            "Authorization": f"Bearer {_jwt()}",
            "X-Modality": "voice",
            "X-User-Location": "-27.4698,153.0251",
        }
    )
    assert configurable[LOCATION_CONFIG_KEY] == (-27.4698, 153.0251)


def test_a_missing_location_header_threads_none_rather_than_omitting_the_key() -> None:
    """``None`` is the explicit "unknown" the tool reads; the key is always present.

    A text client sends no such header and must still get a working turn — this is the ordinary
    case, not a degraded one.
    """
    from concierge.config import LOCATION_CONFIG_KEY

    configurable = _configurable_for({"Authorization": f"Bearer {_jwt()}"})
    assert configurable[LOCATION_CONFIG_KEY] is None


def test_a_hostile_location_header_is_dropped_rather_than_forwarded() -> None:
    """The value is unsigned and caller-supplied, so a bad one must never reach the graph verbatim.

    Forwarding the raw string would put attacker-controlled text where a coordinate pair is
    expected — the same class of mistake as letting an unrecognised modality reach a trace tag.
    """
    from concierge.config import LOCATION_CONFIG_KEY

    configurable = _configurable_for(
        {"Authorization": f"Bearer {_jwt()}", "X-User-Location": "'; DROP TABLE bookings;--"}
    )
    assert configurable[LOCATION_CONFIG_KEY] is None


def test_the_location_header_never_alters_the_principal() -> None:
    """The safety argument for accepting it unsigned, asserted at the boundary that matters.

    Identity comes from the bearer token alone. A caller who asserts a location must be exactly as
    privileged as one who does not.
    """
    from concierge.tools.principal import PRINCIPAL_CONFIG_KEY

    with_location = _configurable_for(
        {"Authorization": f"Bearer {_jwt()}", "X-User-Location": "-27.4698,153.0251"}
    )
    without = _configurable_for({"Authorization": f"Bearer {_jwt()}"})

    assert with_location[PRINCIPAL_CONFIG_KEY] == without[PRINCIPAL_CONFIG_KEY]
    assert with_location[PRINCIPAL_CONFIG_KEY].businesses == ()


# --- GET /v1/voice/context (`realtime-voice-front` #96, FR-003/FR-004/FR-005) -------------------


def _context_client(backend: Any = None) -> TestClient:
    """A client exercising ONLY the new endpoint — no scripted model/graph needed, since
    ``/v1/voice/context`` never touches the graph (mirrors ``_client``'s shape for ``/v1/chat``)."""
    return TestClient(create_app(backend=backend if backend is not None else StubBackend(now=NOW)))


def test_context_endpoint_refuses_without_a_bearer_token() -> None:
    """T-006: fail closed — no ``Authorization`` header at all."""
    client = _context_client()

    resp = client.get("/v1/voice/context")

    assert resp.status_code == 401


def test_context_endpoint_refuses_a_credential_that_fails_verification() -> None:
    """T-006, and proves the guard is actually REACHED rather than vacuously passing: a
    well-formed-looking but garbage bearer token must still be refused by the SAME dependency
    ``/v1/chat`` uses (``require_principal``), not bypassed for this endpoint.
    """
    client = _context_client()

    resp = client.get("/v1/voice/context", headers={"Authorization": "Bearer not-a-jwt"})

    assert resp.status_code == 401


def test_context_endpoint_returns_identity_and_upcoming_bookings() -> None:
    """T-005: the seeded payload's SOURCE — the endpoint itself — carries the caller's name and
    their upcoming bookings, built from the real ``my_bookings`` capability (no business logic
    added here).
    """
    client = _context_client()

    resp = client.get("/v1/voice/context", headers={"Authorization": f"Bearer {_jwt('u1')}"})

    assert resp.status_code == 200
    body = resp.json()
    assert "bookings" in body
    assert isinstance(body["bookings"], list)
    # display_name: squoot_be's client JWT carries no name claim today (api/auth.py), so the
    # nameless case is what a real token resolves to — the field must still be present as the key
    # a nameless preload degrades to, not an error.
    assert "display_name" in body


def test_context_endpoint_payload_contains_no_availability_slot_or_price_field() -> None:
    """T-008: absence asserted on the SERIALIZED ENVELOPE (the actual JSON bytes on the wire), with
    a paired POSITIVE CONTROL that proves this assertion is capable of failing — a payload that DOES
    carry a banned field must be caught by the same check, or the absence assertion is vacuous.

    ``timezone`` is banned INSIDE a booking entry and allowed on the envelope, and the distinction
    is the whole point of the rule rather than an exception to it. On a booking, a timezone is an
    operational fact about a business that the fast agent could restate as though it had looked it
    up — the hazard T-008 exists to stop. On the envelope it is the CALLER'S OWN clock, paired
    with ``timezone_source`` saying how weak that claim is, and it is there because without it the
    agent could not resolve "this Friday" at all. Nested entries are still checked absolutely, so
    a timezone appearing on a booking still fails this test.
    """
    banned_keys = {"price", "prices", "availability", "slot", "slots", "location_id", "timezone"}
    envelope_allowed = {"timezone", "timezone_source", "current_date", "weekday"}

    def _assert_no_banned_keys(payload: Any, *, top_level: bool = False) -> None:
        """Walk the whole JSON structure — banned fields must not appear anywhere, not just at the
        top level (a booking entry is exactly where a stray price would actually show up)."""
        if isinstance(payload, dict):
            allowed = envelope_allowed if top_level else set()
            found = (banned_keys & payload.keys()) - allowed
            assert not found, f"banned field(s) {found} present in payload: {payload}"
            for value in payload.values():
                _assert_no_banned_keys(value)
        elif isinstance(payload, list):
            for item in payload:
                _assert_no_banned_keys(item)

    client = _context_client()
    resp = client.get("/v1/voice/context", headers={"Authorization": f"Bearer {_jwt('u1')}"})
    assert resp.status_code == 200

    # The real assertion: the actual endpoint response carries no banned field anywhere, except
    # the caller's own clock on the envelope itself (see the docstring).
    _assert_no_banned_keys(resp.json(), top_level=True)

    # POSITIVE CONTROL: a payload that DOES carry a banned field, run through the identical
    # checker, must fail — proving the absence check above is not vacuously passing because the
    # walker itself is broken or too narrow to ever trigger.
    poisoned = {
        "display_name": "Radik",
        "bookings": [
            {
                "booking_ref": "SQ_0001",
                "business_name": "Sharp and Co.",
                "service": "Haircut",
                "start_at": "2026-07-17T15:00:00Z",
                "status": "confirmed",
                "price": 45.0,  # the exact hazard FR-005/INV-006 forbid
            }
        ],
    }
    with pytest.raises(AssertionError):
        _assert_no_banned_keys(poisoned)

    # SECOND POSITIVE CONTROL, for the envelope exemption specifically: allowing `timezone` on the
    # envelope must NOT have allowed it on a booking, which is where it would actually be an
    # operational fact the agent could restate as though it had looked it up. Same checker, same
    # top_level=True as the real payload above — only the nesting differs.
    poisoned_booking_timezone = {
        "display_name": "Radik",
        "timezone": "Australia/Brisbane",  # allowed here: the caller's own clock
        "bookings": [
            {
                "booking_ref": "SQ_0001",
                "service": "Haircut",
                "start_at": "2026-07-17T15:00:00Z",
                "status": "confirmed",
                "timezone": "Australia/Brisbane",  # NOT allowed here
            }
        ],
    }
    with pytest.raises(AssertionError):
        _assert_no_banned_keys(poisoned_booking_timezone, top_level=True)


def _backend_with_own_booking(user_id: str = "u1") -> StubBackend:
    """A stub whose only committed booking is owned by ``user_id``.

    The stub's default has NO booking for a fresh user (only ``SQ_0999``, owned by
    ``"someone-else"`` — see ``StubBackend.__init__``), so TC-032/033 (which need a real
    ``booking_ref`` to actually flow through the preload's substitution) must seed one of their
    own. A ref with no ``_booking_owner`` entry is treated as the caller's own per that
    constructor's own comment, so no entry is added here.
    """
    from concierge.tools.contracts import Booking, BookingStatus

    backend = StubBackend(now=NOW)
    backend._committed["seed:SQ_OWN1"] = Booking(
        booking_ref="SQ_OWN1",
        business_id="biz_salon_1",
        business_name="Sharp and Co. Barbers",
        location_id="loc_bne_valley",
        timezone="Australia/Brisbane",
        service="Men's Haircut",
        staff_name="Devon",
        start_at=SLOT,
        end_at=SLOT,
        status=BookingStatus.CONFIRMED,
    )
    return backend


def test_tc032_voice_context_booking_ref_reaches_the_vendor_only_as_a_handle() -> None:
    """TC-032 (FR-021c): a voice session seed containing an identifier — here booking_ref — must
    have that identifier appear ONLY as a handle in what is sent to the vendor.
    """
    client = _context_client(backend=_backend_with_own_booking())

    resp = client.get("/v1/voice/context", headers={"Authorization": f"Bearer {_jwt('u1')}"})

    assert resp.status_code == 200
    body = resp.json()
    assert body["bookings"], "fixture must actually seed a booking for this to be meaningful"
    booking_ref = body["bookings"][0]["booking_ref"]
    assert booking_ref != "SQ_OWN1", "the real identifier must not reach the vendor-bound payload"
    assert booking_ref.startswith("h_"), (
        f"expected a handle (see tools/handles.py::looks_like_a_handle), got {booking_ref!r}"
    )


def test_tc033_positive_control_unsubstituted_identifier_would_be_caught() -> None:
    """TC-033 (FR-021c, positive control): with substitution DISABLED, the same seed DOES carry the
    real identifier — proving TC-032's assertion is capable of failing rather than vacuously
    passing on a checker too narrow to ever trigger.

    "Substitution disabled" is simulated the same way ``test_context_endpoint_payload_contains_no_
    availability_slot_or_price_field`` proves its own absence check: build the poisoned payload the
    endpoint would have produced had it skipped ``store.substitute`` (i.e. serialized ``Booking``
    directly, the way the endpoint did before 74484f5), and run TC-032's own assertion against it.
    """
    backend = _backend_with_own_booking()
    from concierge.tools.capabilities import my_bookings
    from concierge.tools.principal import Principal

    async def _unsubstituted_ref() -> str:
        bookings = await my_bookings(Principal(user_id="u1"), backend)
        return bookings[0].booking_ref

    import asyncio

    booking_ref = asyncio.run(_unsubstituted_ref())

    assert booking_ref == "SQ_OWN1"
    with pytest.raises(AssertionError):
        assert booking_ref.startswith("h_"), (
            f"expected a handle (see tools/handles.py::looks_like_a_handle), got {booking_ref!r}"
        )


def test_context_endpoint_caller_with_no_bookings_still_returns_identity() -> None:
    """T-045/EC-008: a caller with no bookings gets an empty ``bookings`` list, not an error and not
    a fabricated one — the greeting-by-name-with-no-claims case is built from THIS shape.
    """
    client = _context_client()

    resp = client.get("/v1/voice/context", headers={"Authorization": f"Bearer {_jwt('nobody')}"})

    assert resp.status_code == 200
    body = resp.json()
    assert body["bookings"] == []
