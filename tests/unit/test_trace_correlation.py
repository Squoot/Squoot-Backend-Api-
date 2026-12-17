"""One turn traceable end to end: Langfuse trace <-> conversation log, and how a hold settled.

Driven through the real assembly — ``create_app`` over ``build_graph`` with the stub backend and a
scripted model — and the real Langfuse SDK: a ``Langfuse`` client built the way
``configure_tracing`` builds it (same masking hook), exporting into an in-memory OTel exporter
instead of the network. What is asserted is what would egress, after the masking hook ran.

* the turn's trace carries ``call_id`` / ``turn_id`` as trace metadata, unmasked;
* ``turn_end`` names the trace (``trace_id``), on its record and on its application log line;
* a ``hold_outcome`` event in the confirming turn's trace says committed / released / refused /
  outcome_unknown, under the ``confirm`` span;
* with tracing off nothing new is logged.
"""

from __future__ import annotations

import logging
import uuid
from collections.abc import Iterator
from typing import Any

import pytest
from fastapi.testclient import TestClient
from langchain_core.messages import AIMessage
from langfuse import Langfuse
from langfuse._client.resource_manager import LangfuseResourceManager
from langfuse.types import MaskOtelSpansParams, OtelSpanData, OtelSpanIdentifier
from opentelemetry.sdk.trace import ReadableSpan, TracerProvider
from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter

import concierge.observability as observability
import concierge.observability.conversation_log as conversation_log_module
from concierge.observability.masking import REDACTED_MARKER, build_mask_otel_spans_hook
from concierge.tools.backend import BackendError, CommitOutcomeUnknown, HoldExpired
from tests.unit._helpers import RecordingConversationLog
from tests.unit.test_conversation_log_agents import HOLD_CALL, _client, _turn

CALL_ID = "SmallWebRTCConnection#3-0a1b2c3d4e5f60718293a4b5c6d7e8f9"
TRACE_META = "langfuse.trace.metadata."
OBS_META = "langfuse.observation.metadata."


class _Traced:
    def __init__(self, client: Langfuse, exporter: InMemorySpanExporter) -> None:
        self.client = client
        self.exporter = exporter

    def spans(self) -> list[ReadableSpan]:
        self.client.flush()
        return list(self.exporter.get_finished_spans())


@pytest.fixture
def traced(monkeypatch: pytest.MonkeyPatch) -> Iterator[_Traced]:
    """Tracing on, exporting in memory, masked exactly as in production."""
    # ``CallbackHandler()`` resolves the one registered client; clients other tests built stay
    # registered for the process, and with more than one it hands out a disabled client.
    monkeypatch.setattr(LangfuseResourceManager, "_instances", {})
    exporter = InMemorySpanExporter()
    client = Langfuse(
        public_key=f"pk-test-trace-{uuid.uuid4().hex}",
        secret_key="sk-test-trace",
        base_url="http://localhost:1",
        tracer_provider=TracerProvider(),
        span_exporter=exporter,
        mask_otel_spans=build_mask_otel_spans_hook(True),
    )
    monkeypatch.setattr(observability, "_client", client)
    try:
        yield _Traced(client, exporter)
    finally:
        client.shutdown()


@pytest.fixture
def log(monkeypatch: pytest.MonkeyPatch) -> RecordingConversationLog:
    recording = RecordingConversationLog()
    monkeypatch.setattr(conversation_log_module, "_log", recording)
    return recording


@pytest.fixture
def flow_lines(caplog: pytest.LogCaptureFixture) -> pytest.LogCaptureFixture:
    caplog.set_level(logging.INFO, logger="concierge.call_flow")
    return caplog


def _trace_id(span: ReadableSpan) -> str:
    assert span.context is not None
    return format(span.context.trace_id, "032x")


def _turn_end(log: RecordingConversationLog, turn_id: str) -> dict[str, Any]:
    [end] = [r for r in log.records if r["event"] == "turn_end" and r.get("turn_id") == turn_id]
    return end


def _outcomes(spans: list[ReadableSpan]) -> list[ReadableSpan]:
    return [s for s in spans if s.name == "hold_outcome"]


def _meta(span: ReadableSpan) -> dict[str, Any]:
    attributes = dict(span.attributes or {})
    return {k[len(OBS_META) :]: v for k, v in attributes.items() if k.startswith(OBS_META)}


def _book_and_answer(
    client: TestClient, answer: str
) -> tuple[list[tuple[str, dict]], list[tuple[str, dict]]]:
    proposed = _turn(
        client,
        {"message": "book a Men's Haircut at 3pm"},
        **{"X-Call-Id": CALL_ID, "X-Turn-Id": "turn-a"},
    )
    answered = _turn(client, {"message": answer}, **{"X-Call-Id": CALL_ID, "X-Turn-Id": "turn-b"})
    return proposed, answered


def test_a_traced_turn_carries_its_ids_and_its_turn_end_names_the_trace(
    traced: _Traced, log: RecordingConversationLog, flow_lines: pytest.LogCaptureFixture
) -> None:
    client = _client([AIMessage(content="Hello there, how can I help?")])

    _turn(client, {"message": "hi"}, **{"X-Call-Id": CALL_ID, "X-Turn-Id": "turn-a"})

    spans = traced.spans()
    [root] = [s for s in spans if s.parent is None]
    attributes = dict(root.attributes or {})
    assert attributes[TRACE_META + "call_id"] == CALL_ID
    assert attributes[TRACE_META + "turn_id"] == "turn-a"
    assert attributes["session.id"].endswith(":s1"), "the session correlation is unchanged"
    # Every span of the trace carries them as its own metadata too; the turn's words stay masked.
    assert all(dict(s.attributes or {}).get(OBS_META + "turn_id") == "turn-a" for s in spans)
    assert all(dict(s.attributes or {}).get(OBS_META + "call_id") == CALL_ID for s in spans)
    assert attributes["langfuse.observation.input"] == REDACTED_MARKER
    # The rest of the metadata is still redacted: the allowlist is these keys only.
    thread_keys = [k for k in attributes if k.endswith(".thread_id")]
    assert thread_keys and all(attributes[k] == REDACTED_MARKER for k in thread_keys)

    end = _turn_end(log, "turn-a")
    assert end["trace_id"] == _trace_id(root)
    assert end["call_id"] == CALL_ID
    [line] = [r.getMessage() for r in flow_lines.records if "event=turn_end" in r.getMessage()]
    assert f"trace_id={_trace_id(root)}" in line
    assert "turn_id=turn-a" in line


def test_a_yes_that_books_records_committed_in_the_confirming_turn_s_trace(
    traced: _Traced, log: RecordingConversationLog
) -> None:
    client = _client([AIMessage(content="", tool_calls=[HOLD_CALL])])

    _book_and_answer(client, "yes")

    spans = traced.spans()
    [outcome] = _outcomes(spans)
    [committed] = [r for r in log.records if r["event"] == "hold_committed"]
    meta = _meta(outcome)
    assert meta["hold_id"] == committed["hold_id"]
    assert meta["status"] == "committed"
    assert meta["booking_status"] == committed["status"]
    # In the trace the "yes" turn opened, and that is the trace its turn_end names.
    assert _trace_id(outcome) == _turn_end(log, "turn-b")["trace_id"]
    assert _turn_end(log, "turn-a")["trace_id"] != _turn_end(log, "turn-b")["trace_id"]
    # Under the node that committed it, not loose at the trace's root.
    by_id = {s.context.span_id: s for s in spans if s.context is not None}
    assert outcome.parent is not None
    assert by_id[outcome.parent.span_id].name == "confirm"


def test_a_no_records_released(traced: _Traced, log: RecordingConversationLog) -> None:
    client = _client([AIMessage(content="", tool_calls=[HOLD_CALL])])

    _book_and_answer(client, "no")

    [outcome] = _outcomes(traced.spans())
    [released] = [r for r in log.records if r["event"] == "hold_released"]
    assert _meta(outcome) == {
        "hold_id": released["hold_id"],
        "status": "released",
        "release_ok": "true",
    }
    assert _trace_id(outcome) == _turn_end(log, "turn-b")["trace_id"]


_RELEASED = {"status": "released", "release_ok": "true"}


@pytest.mark.parametrize(
    ("raised", "expected"),
    [
        # A refused commit is then released, as its call-flow steps say; an unknown one never is.
        (
            BackendError("Payment is needed first.", code="prepayment_required"),
            [{"status": "refused", "reason": "refused", "code": "prepayment_required"}, _RELEASED],
        ),
        (
            HoldExpired("That hold lapsed; create a new one."),
            [{"status": "refused", "reason": "expired"}, _RELEASED],
        ),
        (
            CommitOutcomeUnknown("the commit's answer never arrived"),
            [{"status": "outcome_unknown"}],
        ),
    ],
)
def test_a_yes_the_backend_did_not_book_records_why(
    traced: _Traced,
    log: RecordingConversationLog,
    monkeypatch: pytest.MonkeyPatch,
    raised: Exception,
    expected: list[dict[str, str]],
) -> None:
    client = _client([AIMessage(content="", tool_calls=[HOLD_CALL])])

    async def _refuse(*_args: Any, **_kwargs: Any) -> Any:
        raise raised

    backend = client.app.state.backend  # type: ignore[attr-defined]
    monkeypatch.setattr(backend, "confirm_hold", _refuse)

    _book_and_answer(client, "yes")

    outcomes = sorted(_outcomes(traced.spans()), key=lambda s: s.start_time or 0)
    [proposed] = [r for r in log.records if r["event"] == "hold_proposed"]
    assert [_meta(o) for o in outcomes] == [{"hold_id": proposed["hold_id"], **e} for e in expected]
    assert {_trace_id(o) for o in outcomes} == {_turn_end(log, "turn-b")["trace_id"]}
    # The backend's own text never rides along.
    assert all(str(raised) not in str(v) for o in outcomes for v in (o.attributes or {}).values())
    assert not [r for r in log.records if r["event"] == "hold_committed"]


def test_with_tracing_off_nothing_new_is_logged(
    log: RecordingConversationLog,
    flow_lines: pytest.LogCaptureFixture,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(observability, "_client", None)
    client = _client([AIMessage(content="", tool_calls=[HOLD_CALL])])

    _book_and_answer(client, "yes")

    ends = [r for r in log.records if r["event"] == "turn_end"]
    assert len(ends) == 2
    assert all("trace_id" not in r for r in ends)
    assert not [r for r in flow_lines.records if "trace_id=" in r.getMessage()]
    assert [r for r in log.records if r["event"] == "hold_committed"], "the step itself still logs"


def test_trace_metadata_is_unchanged_off_and_drops_an_id_not_shaped_like_one(
    traced: _Traced,
) -> None:
    stamped = observability.trace_metadata(
        user_id="u1", session_id="u1:s1", modality="voice", call_id="c-1", turn_id="not an id!"
    )
    assert stamped == {
        "langfuse_user_id": "u1",
        "langfuse_session_id": "u1:s1",
        "langfuse_tags": ["modality:voice"],
        "call_id": "c-1",
    }


def test_trace_hold_outcome_outside_a_traced_run_does_nothing(traced: _Traced) -> None:
    observability.trace_hold_outcome("hold_committed", {"hold_id": "h1", "status": "confirmed"})
    observability.trace_hold_outcome("gate_asked", {"hold_id": "h1"})

    assert traced.spans() == []


# --- the masking hook's allowlist: ids and enums only, in their exact shape ----------------------


def _masked(attributes: dict[str, object]) -> dict[str, object]:
    """``attributes`` as they would egress through the production hook."""
    identifier = OtelSpanIdentifier(trace_id="a" * 32, span_id="b" * 16)
    span = OtelSpanData(
        trace_id="a" * 32,
        span_id="b" * 16,
        parent_span_id=None,
        name="LangGraph",
        instrumentation_scope_name="langfuse-sdk",
        instrumentation_scope_version="1.0",
        attributes=attributes,
        resource_attributes={},
    )
    hook = build_mask_otel_spans_hook(True)
    assert hook is not None
    result = hook(params=MaskOtelSpansParams(spans={identifier: span}))
    assert result is not None
    patch = result.span_patches.get(identifier)
    return {**attributes, **(patch.set_attributes if patch is not None else {})}


def test_the_correlation_ids_and_outcome_fields_pass_in_their_own_shape() -> None:
    attributes: dict[str, object] = {
        TRACE_META + "call_id": CALL_ID,
        TRACE_META + "turn_id": "turn-a",
        OBS_META + "turn_id": "0a1b2c3d4e5f60718293a4b5c6d7e8f9",
        OBS_META + "hold_id": "6b1f0c1e-2f4e-4b8a-9d55-0b6c1f3e8a10",
        OBS_META + "status": "outcome_unknown",
        OBS_META + "booking_status": "confirmed",
        OBS_META + "release_ok": "false",
        OBS_META + "reason": "expired",
        OBS_META + "code": "prepayment_required",
    }
    assert _masked(attributes) == attributes


@pytest.mark.parametrize(
    ("key", "value"),
    [
        (TRACE_META + "call_id", "Wilhelmina Zothique"),  # words, not an id
        (TRACE_META + "turn_id", "x" * 129),  # longer than an id
        (OBS_META + "hold_id", 42),  # not a string
        (OBS_META + "status", "booked it for Priya"),  # not one of the four
        (OBS_META + "reason", "slot_taken"),  # a code is not a reason class
        (OBS_META + "code", "Payment needed"),  # not an enum
        (OBS_META + "call_id.name", "c-1"),  # a nested sub-key
        (OBS_META + "thread_id", "u1:s1"),  # every other key, as before
        ("langfuse.observation.input", "c-1"),  # never the free-text keys
    ],
)
def test_anything_else_under_those_keys_is_still_redacted(key: str, value: object) -> None:
    assert _masked({key: value})[key] == REDACTED_MARKER
