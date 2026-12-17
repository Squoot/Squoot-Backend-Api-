"""A booking a caller can confirm on their screen (2026-10-15, dev calls #19 and #22).

On those calls the concierge placed a hold and asked "Shall I book …?", the caller said yes five
times, and every ``submit_gate_answer`` came back with no transcript: nothing could be booked by
voice. The confirmation card is the way past a transcript that will not come
(``transport/confirm_card.py``). These tests drive the REAL assembly — ``realtime_stages`` +
``build_pipeline`` against the vendor's real receive loop on a fake socket — with every brain turn
answered by the REAL ``/v1/chat`` app over the real graph and stub backend, the app's RTVI messages
queued into the pipeline as the transport delivers them, and the server messages read where
Pipecat's RTVI observer sends them.
"""

from __future__ import annotations

import asyncio
import logging
from collections.abc import AsyncIterator
from typing import Any

import httpx
import pytest
from langchain_core.messages import AIMessage
from langgraph.checkpoint.memory import InMemorySaver
from pipecat.frames.frames import BotStartedSpeakingFrame, BotStoppedSpeakingFrame, EndFrame
from pipecat.processors.frame_processor import FrameDirection
from pipecat.processors.frameworks.rtvi.frames import RTVIClientMessageFrame
from pipecat.services.openai.realtime import events as realtime_events

import concierge.observability.conversation_log as conversation_log_module
from concierge.api import create_app
from concierge.brain.graph import build_graph
from concierge.observability.call_flow import CALL_FLOW_EVENTS
from concierge.observability.conversation_log import ConversationRecorder
from concierge.tools.backend import StubBackend
from concierge.tools.principal import Principal
from concierge.transport.bridge import BrainBridge
from concierge.transport.delegation import ASK_THE_CONCIERGE_TOOL_NAME
from concierge.transport.gate_answer import (
    DEFAULT_GATE_ANSWER_UNHEARD_MESSAGE,
    GATE_ANSWER_TAPPED_RESULT,
    GATE_ANSWER_TOOL_NAME,
    GATE_ANSWER_UNHEARD_ON_SCREEN_MESSAGE,
)
from tests.unit._a2ui import CAPS, a2ui_messages, book
from tests.unit._helpers import RecordingConversationLog, binding_for_tests
from tests.unit.test_call_flow_log import CALL_ID, _assert_in_order, _Call, _flow, _timeline
from tests.unit.test_conversation_log_agents import StreamingScriptedModel
from tests.unit.test_transport_gate_answer_replays import (
    _bot,
    _gate_call,
    _question_heard,
    _transcription_failed,
    _voice,
)
from tests.unit.test_transport_pipeline import (
    _GATE_HOLD_CALL,
    _GATE_NOW,
    CANCEL_ASYNC_TOOL_NAME,
    _caller_audio_item,
    _caller_transcript,
    _FakeVendor,
    _gate_jwt,
    _indices,
    _output_indices,
    _realtime_worker_with_vendor,
    _run,
    _session_tool_names,
    _vendor_response_done,
    _wait_for,
)

BOOKED = "You're booked with Geoffrey at three."
"""What the brain says once the hold is committed."""
LET_GO = "No problem, I've let that one go."
"""What the brain says once the hold is released."""


class _Brain:
    """Every turn the voice stage sends the brain, by kind — ``delegation`` (``ask_the_concierge``),
    ``words`` (a spoken gate answer, ``message=``) or ``tap`` (``a2ui_action=``) — and a way to
    hold a kind of turn back until the test lets it go. ``confirms`` keeps each tap's
    ``confirmed``, as the app's action carried it."""

    def __init__(self, monkeypatch: pytest.MonkeyPatch, bridge: BrainBridge) -> None:
        self.turns: list[str] = []
        self.confirms: list[dict[str, Any]] = []
        self.taps_with_words = 0
        self.held: dict[str, asyncio.Event] = {}
        real_iter_turn = bridge.iter_turn

        async def _iter_turn(session_id: str, **kwargs: Any) -> AsyncIterator[Any]:
            action = kwargs.get("a2ui_action")
            if action is not None:
                kind = "tap"
                self.confirms.append({"confirmed": action["action"]["context"].get("confirmed")})
                self.taps_with_words += kwargs.get("message") is not None
            else:
                kind = "delegation" if kwargs.get("delegated") else "words"
            self.turns.append(kind)
            gate = self.held.get(kind)
            if gate is not None:
                await gate.wait()
            async for event in real_iter_turn(session_id, **kwargs):
                yield event

        monkeypatch.setattr(bridge, "iter_turn", _iter_turn)


async def _assemble(
    monkeypatch: pytest.MonkeyPatch,
    log: RecordingConversationLog,
    after_gate: str = BOOKED,
    caps: bool = True,
    **stage_overrides: Any,
) -> tuple[_Call, _Brain, list[dict[str, Any]]]:
    """The call, its brain, and every RTVI message the app was sent. The model proposes the hold,
    then says ``after_gate`` once the gate is answered — streamed, as a live model's reply is.
    ``stage_overrides`` go to ``realtime_stages`` as they are."""
    monkeypatch.setattr(conversation_log_module, "_log", log)
    model = StreamingScriptedModel(
        replies=[AIMessage(content="", tool_calls=[_GATE_HOLD_CALL]), AIMessage(content=after_gate)]
    )
    backend = StubBackend(now=_GATE_NOW)
    graph = build_graph(
        backend, checkpointer=InMemorySaver(), model_factory=lambda tier, tools: model
    )
    app = create_app(graph=graph, backend=backend)
    client = httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://brain.test")
    bridge = BrainBridge("http://brain.test", client=client)
    brain = _Brain(monkeypatch, bridge)
    flow = ConversationRecorder(
        log, service="voice", channel="voice", session_id="s1", user_id="u1", call_id=CALL_ID
    )
    vendor = _FakeVendor()
    stages, worker, sent, _errors = await _realtime_worker_with_vendor(
        monkeypatch,
        vendor,
        bridge=bridge,
        credential=binding_for_tests(_gate_jwt("u1")),
        call_flow=flow,
        **stage_overrides,
    )
    to_app: list[dict[str, Any]] = []
    original_push_transport_message = worker.rtvi.push_transport_message

    async def _recording_push_transport_message(model: Any, exclude_none: bool = True) -> None:
        to_app.append(model.model_dump(exclude_none=exclude_none))
        await original_push_transport_message(model, exclude_none)

    worker.rtvi.push_transport_message = _recording_push_transport_message  # type: ignore[method-assign]
    if caps:
        # The app says it draws the catalog once the line is up (`concierge-agent-ui` FR-004).
        await worker.queue_frame(
            RTVIClientMessageFrame(msg_id="caps", type="a2ui_capabilities", data=CAPS),
            FrameDirection.DOWNSTREAM,
        )
    return _Call(stages, worker, sent, app, vendor), brain, to_app


def _cards(to_app: list[dict[str, Any]]) -> list[tuple[str, str]]:
    """The card messages the app was sent, in order, each checked against the catalog:
    ``("confirm", hold)`` for a ConfirmBooking card, ``("down", hold)`` for its ``deleteSurface``."""
    out: list[tuple[str, str]] = []
    for m in to_app:
        if m.get("type") != "server-message" or m["data"].get("type") != "a2ui":
            continue
        for message in a2ui_messages(m["data"]):
            if "deleteSurface" in message:
                surface = message["deleteSurface"]["surfaceId"]
                assert surface.startswith("confirm-")
                out.append(("down", surface.removeprefix("confirm-")))
            for component in (message.get("createSurface") or {}).get("components") or []:
                assert component["component"] == "ConfirmBooking"
                assert message["createSurface"]["surfaceId"] == f"confirm-{component['holdId']}"
                out.append(("confirm", component["holdId"]))
    return out


async def _the_card(to_app: list[dict[str, Any]]) -> str:
    """Wait for the hold's card; return its hold id."""
    await _wait_for(lambda: any(kind == "confirm" for kind, _ in _cards(to_app)))
    return [hold for kind, hold in _cards(to_app) if kind == "confirm"][-1]


async def _app_sends(call: _Call, message_type: str, data: Any, label: str) -> None:
    await call.worker.queue_frame(
        RTVIClientMessageFrame(msg_id=label, type=message_type, data=data),
        FrameDirection.DOWNSTREAM,
    )
    await asyncio.sleep(0.05)


def _says(sent: list[Any], words: str) -> list[int]:
    """Where the vendor was asked to say ``words`` and nothing else, with no tools."""
    return [
        i
        for i, e in enumerate(sent)
        if isinstance(e, realtime_events.ResponseCreateEvent)
        and e.response is not None
        and words in (e.response.instructions or "")
        and e.response.tool_choice == "none"
    ]


async def _unheard_yes(call: _Call, index: int) -> str:
    """The caller says yes; the vendor cannot transcribe it; the agent submits it anyway. Returns
    the result, once the vendor has said it."""
    await call.press(f"t{index}")
    await call.release(f"t{index}")
    _caller_audio_item(call.socket, f"caller-{index}")
    _transcription_failed(call, f"caller-{index}")
    _gate_call(call, index)
    result = await call.result(f"tg{index}")
    await _question_heard(call, f"r-said-{index}")
    return result


async def _bookings(call: _Call) -> int:
    return len(await call.app.state.backend.my_bookings(Principal(user_id="u1")))


def _taps(log: RecordingConversationLog) -> list[dict[str, Any]]:
    return _voice(log, "card_tap")


# --- 1. the incident --------------------------------------------------------------------------


async def test_a_yes_that_is_never_transcribed_is_booked_by_a_tap_on_the_card(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Calls #19 and #22, replayed: the hold is proposed and its card sent; two spoken yeses are
    never transcribed (the second, after the app put the card up, says to tap it); the caller taps
    Confirm; the brain is resumed with ``confirm=`` and commits; what it says is said; the card
    comes down."""
    log = RecordingConversationLog()
    call, brain, to_app = await _assemble(monkeypatch, log)
    said_at: list[int] = []

    async def _drive() -> None:
        question = await call.book()
        hold_id = await _the_card(to_app)
        await _question_heard(call, "r-said-0")

        assert await _unheard_yes(call, 1) == DEFAULT_GATE_ANSWER_UNHEARD_MESSAGE
        await _app_sends(call, "confirm_card_shown", {"hold_id": hold_id}, "shown-1")
        assert await _unheard_yes(call, 2) == GATE_ANSWER_UNHEARD_ON_SCREEN_MESSAGE

        await _app_sends(call, "a2ui_action", book(hold_id, True), "tap-1")
        await _wait_for(lambda: bool(_says(call.sent, BOOKED)))
        said_at.extend(_says(call.sent, BOOKED))
        _vendor_response_done(call.socket, "r-said-tap")
        await _wait_for(lambda: _cards(to_app)[-1][0] == "down")
        assert question
        await asyncio.sleep(0.1)
        await call.worker.queue_frame(EndFrame())

    await _run(call.worker, _drive)

    assert await _bookings(call) == 1
    # The brain heard the request and the tap: neither untranscribed yes reached it.
    assert brain.turns == ["delegation", "tap"]
    assert brain.confirms == [{"confirmed": True}]
    assert brain.taps_with_words == 0
    [said] = said_at
    assert call.sent[said].response.instructions.endswith(BOOKED)

    cards = _cards(to_app)
    hold_id = cards[0][1]
    # The hold's card, then its deleteSurface; the card carries the hold only (INV-002).
    assert cards == [("confirm", hold_id), ("down", hold_id)]

    _assert_in_order(
        _timeline(log),
        [
            ("agents", "hold_proposed", {"action": "create"}),
            ("voice", "gate_asked", {"new_gate": True}),
            ("voice", "confirm_card_sent", {"new_gate": True}),
            ("voice", "gate_answer", {"outcome": "transcription_failed"}),
            ("voice", "confirm_card_shown", {"current": True}),
            ("voice", "gate_answer", {"outcome": "transcription_failed"}),
            ("voice", "card_tap", {"outcome": "submitted", "confirmed": True}),
            ("voice", "brain_turn_start", {"kind": "a2ui_action"}),
            ("agents", "turn_start", {"kind": "a2ui_action"}),
            ("agents", "gate_verdict", {"verdict": "yes", "via": "tap"}),
            ("agents", "hold_committed", {}),
            ("agents", "turn_end", {"gate_armed": False}),
            ("voice", "brain_turn_end", {"outcome": "done", "gate_asked": False}),
            ("voice", "confirm_card_cleared", {"reason": "resolved"}),
        ],
    )
    [proposed] = [r for r in _flow(log, "agents") if r["event"] == "hold_proposed"]
    [committed] = [r for r in _flow(log, "agents") if r["event"] == "hold_committed"]
    assert committed["hold_id"] == proposed["hold_id"] == hold_id
    # Never a hold id on the voice stage's own steps.
    for record in _flow(log, "voice"):
        assert hold_id not in str(record), record
    assert {r["event"] for r in _flow(log, "voice")} <= CALL_FLOW_EVENTS


# --- 2. Cancel --------------------------------------------------------------------------------


async def test_a_tap_on_cancel_declines_the_hold_and_takes_the_card_down(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    log = RecordingConversationLog()
    call, brain, to_app = await _assemble(monkeypatch, log, after_gate=LET_GO)

    async def _drive() -> None:
        await call.book()
        hold_id = await _the_card(to_app)
        await _question_heard(call, "r-said-0")
        await _app_sends(call, "a2ui_action", book(hold_id, False), "tap-1")
        await _wait_for(lambda: bool(_says(call.sent, LET_GO)))
        _vendor_response_done(call.socket, "r-said-tap")
        await _wait_for(lambda: _cards(to_app)[-1][0] == "down")
        await call.worker.queue_frame(EndFrame())

    await _run(call.worker, _drive)

    assert await _bookings(call) == 0
    assert brain.turns == ["delegation", "tap"]
    assert brain.confirms == [{"confirmed": False}]
    _assert_in_order(
        _timeline(log),
        [
            ("voice", "card_tap", {"outcome": "submitted", "confirmed": False}),
            ("agents", "gate_verdict", {"verdict": "no", "via": "tap"}),
            ("agents", "hold_declined", {}),
            ("agents", "hold_released", {"ok": True}),
            ("voice", "confirm_card_cleared", {"reason": "resolved"}),
        ],
    )
    assert [kind for kind, _ in _cards(to_app)] == ["confirm", "down"]


async def test_tc004_a_line_whose_app_never_said_it_draws_the_catalog_gets_no_card(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """`concierge-agent-ui` FR-004 (TC-004): without ``a2ui_capabilities`` the gate is still asked
    and said, but no card is sent; the call's history is still told about the hold."""
    log = RecordingConversationLog()
    shown: list[Any] = []
    call, brain, to_app = await _assemble(
        monkeypatch, log, caps=False, card_sent=lambda *a, **k: shown.append(a)
    )

    async def _drive() -> None:
        await call.book()
        await _wait_for(lambda: bool(shown))
        await asyncio.sleep(0.05)
        await call.worker.queue_frame(EndFrame())

    await _run(call.worker, _drive)

    assert _cards(to_app) == []
    assert brain.turns == ["delegation"]


async def test_tc006_a_card_the_app_refused_is_logged_by_its_code_and_answers_nothing(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    """FR-005: a voice ``a2ui_error`` resumes nothing and runs no brain turn; the log line carries
    the error's code only, never its message (INV-004)."""
    log = RecordingConversationLog()
    call, brain, _to_app = await _assemble(monkeypatch, log)
    caplog.set_level(logging.DEBUG)
    error = {"version": "1.0", "error": {"code": "VALIDATION_FAILED", "message": "a@b.example"}}

    async def _drive() -> None:
        await _app_sends(call, "a2ui_error", error, "err-1")
        await _wait_for(lambda: "code=VALIDATION_FAILED" in caplog.text)
        await call.worker.queue_frame(EndFrame())

    await _run(call.worker, _drive)

    assert brain.turns == []
    assert "a@b.example" not in caplog.text


# --- 3. taps that never reach the brain -------------------------------------------------------


async def test_a_tap_that_names_no_armed_hold_or_no_answer_never_reaches_the_brain(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """No gate armed, a stale hold id, malformed data, a renderer error: each is logged and turned
    away, the brain is never called, and a card for a hold this call cannot resume is taken down
    (`concierge-agent-ui` FR-021, FR-023). The armed hold is still there for the tap that is
    right. (A Book tap whose ``confirmed`` is not a bool does reach the brain, which reads it as
    neither a yes nor a no, FR-022: ``test_agent_ui_taps.py``.)"""
    log = RecordingConversationLog()
    call, brain, to_app = await _assemble(monkeypatch, log)

    async def _drive() -> None:
        await _wait_for(lambda: bool(_indices(call.sent, realtime_events.SessionUpdateEvent)))
        await _app_sends(call, "a2ui_action", book("hold_gone", True), "a")
        await call.book()
        hold_id = await _the_card(to_app)
        await _question_heard(call, "r-said-0")
        await _app_sends(call, "a2ui_action", book("hold_old", True), "b")
        no_context = {"name": "confirm", "surfaceId": f"confirm-{hold_id}"}
        await _app_sends(call, "a2ui_action", {"version": "1.0", "action": no_context}, "c")
        renderer_error = {"code": "VALIDATION_FAILED", "surfaceId": f"confirm-{hold_id}"}
        await _app_sends(call, "a2ui_action", {"version": "1.0", "error": renderer_error}, "d")
        await _app_sends(call, "a2ui_action", "confirm", "e")
        await _app_sends(call, "a2ui_action", {"confirmed": True}, "f")
        await _app_sends(call, "a2ui_action", None, "g")
        # The old tap message is ignored altogether (FR-040).
        old = {"hold_id": hold_id, "confirmed": True}
        await _app_sends(call, "confirm_tap", old, "old")
        await asyncio.sleep(0.2)
        assert brain.turns == ["delegation"]
        # The armed hold is untouched: the right tap still books.
        await _app_sends(call, "a2ui_action", book(hold_id, True), "h")
        await _wait_for(lambda: bool(_says(call.sent, BOOKED)))
        _vendor_response_done(call.socket, "r-said-tap")
        await asyncio.sleep(0.1)
        await call.worker.queue_frame(EndFrame())

    await _run(call.worker, _drive)

    assert brain.turns == ["delegation", "tap"]
    assert await _bookings(call) == 1
    assert [(r["outcome"], r.get("reason")) for r in _taps(log)] == [
        ("ignored", "no_gate"),
        ("ignored", "stale_hold"),
        ("ignored", "malformed"),
        ("ignored", "malformed"),
        ("ignored", "malformed"),
        ("ignored", "malformed"),
        ("submitted", None),
    ]
    cleared = [hold for kind, hold in _cards(to_app) if kind == "down"]
    # Each stale card is taken down; then the armed one, once it is answered.
    assert cleared[:2] == ["hold_gone", "hold_old"]
    assert len(cleared) == 3
    stale = [r["reason"] for r in _voice(log, "confirm_card_cleared")]
    assert stale == ["stale_tap", "stale_tap", "resolved"]


async def test_one_hold_is_resumed_once_whichever_answer_comes_first(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A second tap while the first is in flight is turned away; so is a tap while the caller's
    spoken answer is on its way to the brain. The other way round, a spoken answer while a tap is
    in flight is a quiet note to the agent, never a second resume."""
    log = RecordingConversationLog()
    call, brain, to_app = await _assemble(monkeypatch, log)
    quiet_from = 0

    async def _drive() -> None:
        nonlocal quiet_from
        await call.book()
        hold_id = await _the_card(to_app)
        await _question_heard(call, "r-said-0")

        # A spoken "Yes." on its way to the brain: a tap now is turned away.
        brain.held["words"] = asyncio.Event()
        await call.press("t1")
        await call.release("t1")
        call.answer(1, "Yes.")
        await _wait_for(lambda: brain.turns == ["delegation", "words"])
        await _app_sends(call, "a2ui_action", book(hold_id, True), "tap-1")
        assert brain.turns == ["delegation", "words"]
        brain.held["words"].set()
        await call.result("tg1")
        await _wait_for(lambda: _cards(to_app)[-1][0] == "down")
        await _question_heard(call, "r-said-1")
        await call.worker.queue_frame(EndFrame())

    await _run(call.worker, _drive)
    assert await _bookings(call) == 1
    assert brain.turns == ["delegation", "words"]
    assert [(r["outcome"], r.get("reason")) for r in _taps(log)] == [
        ("ignored", "answer_in_flight")
    ]

    # Now a tap first: a second tap and a spoken answer while it is in flight.
    log = RecordingConversationLog()
    call, brain, to_app = await _assemble(monkeypatch, log)

    async def _drive_tap_first() -> None:
        nonlocal quiet_from
        await call.book()
        hold_id = await _the_card(to_app)
        await _question_heard(call, "r-said-0")
        brain.held["tap"] = asyncio.Event()
        await _app_sends(call, "a2ui_action", book(hold_id, True), "tap-1")
        await _wait_for(lambda: brain.turns == ["delegation", "tap"])
        await _app_sends(call, "a2ui_action", book(hold_id, True), "tap-2")
        await _app_sends(call, "a2ui_action", book(hold_id, False), "tap-3")
        await call.press("t1")
        await call.release("t1")
        call.answer(1, "Yes.")
        assert await call.result("tg1") == GATE_ANSWER_TAPPED_RESULT
        quiet_from = _output_indices(call.sent, "tg1")[0]
        await asyncio.sleep(0.2)
        brain.held["tap"].set()
        await _wait_for(lambda: bool(_says(call.sent, BOOKED)))
        _vendor_response_done(call.socket, "r-said-tap")
        await asyncio.sleep(0.1)
        await call.worker.queue_frame(EndFrame())

    await _run(call.worker, _drive_tap_first)
    assert await _bookings(call) == 1
    assert brain.turns == ["delegation", "tap"]
    assert brain.confirms == [{"confirmed": True}]
    assert [(r["outcome"], r.get("reason")) for r in _taps(log)] == [
        ("submitted", None),
        ("ignored", "tap_in_flight"),
        ("ignored", "tap_in_flight"),
    ]
    assert [r["outcome"] for r in _voice(log, "gate_answer")] == ["tapped"]
    # The note asked for no response of its own: the only one after it says the tap's reply.
    creates = [
        i
        for i in _indices(call.sent, realtime_events.ResponseCreateEvent)
        if i > quiet_from and call.sent[i].response is None
    ]
    assert creates == []
    assert len(_says(call.sent, BOOKED)) == 1


async def test_a_tap_while_a_spoken_answer_waits_for_its_transcript_answers_the_gate(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The caller says yes, and taps Confirm while the agent's call still waits for the transcript.
    Nothing of the spoken answer has reached the brain, so the tap is taken; when the words do
    come, they are a quiet note, never a second resume."""
    monkeypatch.setattr("concierge.transport.gate_answer._TRANSCRIPT_WAIT_SECONDS", 30.0)
    log = RecordingConversationLog()
    call, brain, to_app = await _assemble(monkeypatch, log)

    async def _drive() -> None:
        await call.book()
        hold_id = await _the_card(to_app)
        await _question_heard(call, "r-said-0")
        await call.press("t1")
        await call.release("t1")
        _caller_audio_item(call.socket, "caller-1")
        _gate_call(call, 1)  # no transcript yet: the call waits for it
        await _wait_for(lambda: len(_voice(log, "tool_start")) == 2)
        await _app_sends(call, "a2ui_action", book(hold_id, True), "tap-1")
        await _wait_for(lambda: bool(_says(call.sent, BOOKED)))
        _vendor_response_done(call.socket, "r-said-tap")
        _caller_transcript(call.socket, "caller-1", "Yes.")  # the words, at last
        assert await call.result("tg1") == GATE_ANSWER_TAPPED_RESULT
        await asyncio.sleep(0.1)
        await call.worker.queue_frame(EndFrame())

    await _run(call.worker, _drive)

    assert await _bookings(call) == 1
    assert brain.turns == ["delegation", "tap"]
    assert [r["outcome"] for r in _taps(log)] == ["submitted"]
    assert [r["outcome"] for r in _voice(log, "gate_answer")] == ["tapped"]


# --- 4. the unheard line ----------------------------------------------------------------------


async def test_the_unheard_line_names_the_screen_only_once_the_app_shows_the_armed_card(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Before the app reports the card, or after it reports one for another hold, the line is the
    one it always was: an app is never told about a button it may not have. The card still up
    when the call ends is taken down."""
    log = RecordingConversationLog()
    call, brain, to_app = await _assemble(monkeypatch, log)

    async def _drive() -> None:
        await call.book()
        hold_id = await _the_card(to_app)
        await _question_heard(call, "r-said-0")
        assert await _unheard_yes(call, 1) == DEFAULT_GATE_ANSWER_UNHEARD_MESSAGE
        await _app_sends(call, "confirm_card_shown", {"hold_id": "hold_old"}, "shown-1")
        assert await _unheard_yes(call, 2) == DEFAULT_GATE_ANSWER_UNHEARD_MESSAGE
        await _app_sends(call, "confirm_card_shown", {"held": hold_id}, "shown-2")
        assert await _unheard_yes(call, 3) == DEFAULT_GATE_ANSWER_UNHEARD_MESSAGE
        await _app_sends(call, "confirm_card_shown", {"hold_id": hold_id}, "shown-3")
        assert await _unheard_yes(call, 4) == GATE_ANSWER_UNHEARD_ON_SCREEN_MESSAGE
        await call.worker.queue_frame(EndFrame())

    await _run(call.worker, _drive)

    assert brain.turns == ["delegation"]
    assert [r["current"] for r in _voice(log, "confirm_card_shown")] == [False, True]
    cards = _cards(to_app)
    hold_id = cards[0][1]
    assert cards == [
        ("confirm", hold_id),
        ("down", "hold_old"),
        ("down", hold_id),
    ]
    assert [r["reason"] for r in _voice(log, "confirm_card_cleared")] == [
        "stale_shown",
        "session_end",
    ]
    assert DEFAULT_GATE_ANSWER_UNHEARD_MESSAGE != GATE_ANSWER_UNHEARD_ON_SCREEN_MESSAGE


# --- 5. a tap over the question ---------------------------------------------------------------


async def test_a_tap_while_the_question_plays_cuts_it_and_the_reply_is_said(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The caller taps Confirm before the question has finished: the bot stops as it would for a
    press (the vendor's response is cancelled), the brain is resumed, and its reply is said once
    the cut speech is over."""
    log = RecordingConversationLog()
    call, brain, to_app = await _assemble(monkeypatch, log)
    tapped_at = 0

    async def _drive() -> None:
        nonlocal tapped_at
        await call.book()
        hold_id = await _the_card(to_app)
        await _bot(call, BotStartedSpeakingFrame)  # the question starts playing
        tapped_at = len(call.sent)
        await _app_sends(call, "a2ui_action", book(hold_id, True), "tap-1")
        await _wait_for(
            lambda: bool(_indices(call.sent[tapped_at:], realtime_events.ResponseCancelEvent))
        )
        # The cut speech ends: the output stops, and the vendor finishes the cancelled response.
        await _bot(call, BotStoppedSpeakingFrame)
        _vendor_response_done(call.socket, "r-said-0")
        await _wait_for(lambda: bool(_says(call.sent, BOOKED)))
        _vendor_response_done(call.socket, "r-said-tap")
        await asyncio.sleep(0.1)
        await call.worker.queue_frame(EndFrame())

    await _run(call.worker, _drive)

    assert await _bookings(call) == 1
    assert brain.turns == ["delegation", "tap"]
    [cancel] = [
        tapped_at + i for i in _indices(call.sent[tapped_at:], realtime_events.ResponseCancelEvent)
    ]
    [said] = _says(call.sent, BOOKED)
    assert cancel < said
    # The tap cut the question, as a press over it does.
    _assert_in_order(
        _flow(log, "voice"),
        [
            ("voice", "bot_speech_start", {}),
            ("voice", "card_tap", {"outcome": "submitted", "confirmed": True}),
            ("voice", "gate_question_cut", {}),
        ],
    )
    assert [r["event"] for r in _flow(log, "agents")].count("hold_committed") == 1


async def test_a_tap_with_nothing_playing_interrupts_nothing(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The other side of the cut: with the question over, a tap cancels no response and clears
    no caller audio — it only resumes the gate."""
    log = RecordingConversationLog()
    call, _brain, to_app = await _assemble(monkeypatch, log)
    tapped_at = 0

    async def _drive() -> None:
        nonlocal tapped_at
        await call.book()
        hold_id = await _the_card(to_app)
        await _question_heard(call, "r-said-0")
        tapped_at = len(call.sent)
        await _app_sends(call, "a2ui_action", book(hold_id, True), "tap-1")
        await _wait_for(lambda: bool(_says(call.sent, BOOKED)))
        _vendor_response_done(call.socket, "r-said-tap")
        await asyncio.sleep(0.1)
        await call.worker.queue_frame(EndFrame())

    await _run(call.worker, _drive)

    assert not _indices(call.sent[tapped_at:], realtime_events.ResponseCancelEvent)
    assert not _indices(call.sent[tapped_at:], realtime_events.InputAudioBufferClearEvent)
    assert await _bookings(call) == 1


# --- 6. the model's tools ---------------------------------------------------------------------


async def test_the_card_gives_the_realtime_model_no_tool(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The card is the app's and the brain's, never the model's: every session the vendor is told
    about, through a tap that books, carries the same two brain tools it always did."""
    log = RecordingConversationLog()
    call, _brain, to_app = await _assemble(monkeypatch, log)

    async def _drive() -> None:
        await call.book()
        hold_id = await _the_card(to_app)
        await _question_heard(call, "r-said-0")
        await _app_sends(call, "a2ui_action", book(hold_id, True), "tap-1")
        await _wait_for(lambda: bool(_says(call.sent, BOOKED)))
        _vendor_response_done(call.socket, "r-said-tap")
        await asyncio.sleep(0.1)
        await call.worker.queue_frame(EndFrame())

    await _run(call.worker, _drive)

    declared = call.stages.realtime_llm._settings.session_properties.tools.standard_tools  # noqa: SLF001
    assert {tool.name for tool in declared} == {ASK_THE_CONCIERGE_TOOL_NAME, GATE_ANSWER_TOOL_NAME}
    updates = _indices(call.sent, realtime_events.SessionUpdateEvent)
    assert updates
    for i in updates:
        assert set(_session_tool_names(call.sent[i])) == {
            ASK_THE_CONCIERGE_TOOL_NAME,
            GATE_ANSWER_TOOL_NAME,
            CANCEL_ASYNC_TOOL_NAME,
        }
    assert await _bookings(call) == 1
