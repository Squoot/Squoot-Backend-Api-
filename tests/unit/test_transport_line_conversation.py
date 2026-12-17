"""The voice line's conversation and its chat boundaries (D2/D3, ``transport/line_conversation.py``),
through the real assembled pipeline against a fake vendor.

- ``chat_open {conversation_id}`` moves the line at the next press, with no redial: one new vendor
  session (seeded with that conversation's history), the press committed on it, every tool turn
  sent to that conversation's brain thread, history switched once the press is over.
- ``chat_close`` after a spoken turn starts a new conversation at the next press, announced to the
  app (``conversation_started``) at that press's release.
- Boundaries that change nothing (the conversation the line is on, a fresh one) move nothing, and
  a press with no boundary is the push-to-talk it always was.
"""

from __future__ import annotations

import asyncio
import uuid
from typing import Any

import pytest
from pipecat.frames.frames import EndFrame
from pipecat.processors.frame_processor import FrameDirection
from pipecat.processors.frameworks.rtvi.frames import RTVIClientMessageFrame
from pipecat.services.openai.realtime import events as realtime_events

from concierge.conversation_history import HistoryMessage
from concierge.transport.line_conversation import (
    CONVERSATION_STARTED_MESSAGE_TYPE,
    ChatBoundaryProcessor,
    LineConversation,
    canonical_conversation_id,
    current_session_id,
)
from tests.unit.test_transport_pipeline import (
    _caller_audio,
    _FakeVendor,
    _indices,
    _pushed_to_talk,
    _realtime_worker_with_vendor,
    _run,
    _wait_for,
)


@pytest.fixture(autouse=True)
def _clear_settings_cache() -> Any:
    from concierge.config import get_settings

    get_settings.cache_clear()
    yield
    get_settings.cache_clear()


HOME = str(uuid.uuid4())
KEPT = str(uuid.uuid4())
KEPT_WORDS = "earlier: a haircut at Brisbane Barbers on Friday"
TURN_AUDIO = b"\x09\x00" * 8_000


class _Line:
    """Everything the runner wires to a line, recorded."""

    def __init__(self, *, found: bool = True) -> None:
        self.found = found
        self.reads: list[str] = []
        self.seeded: list[tuple[str, list[str]]] = []
        self.moves: list[tuple[str, str, bool]] = []
        self.history_moves: list[tuple[str, bool]] = []

    async def read(self, conversation_id: str) -> list[HistoryMessage] | None:
        self.reads.append(conversation_id)
        if not self.found:
            return None
        return [HistoryMessage(speaker="client", text=KEPT_WORDS)]

    async def seed(self, conversation_id: str, messages: Any) -> None:
        self.seeded.append((conversation_id, [m.text for m in messages]))

    def moved(self, old: str, new: str, named: bool) -> None:
        self.moves.append((old, new, named))

    def history_moved(self, new: str, named: bool) -> None:
        self.history_moves.append((new, named))


async def _assemble(
    monkeypatch: pytest.MonkeyPatch, line: _Line, conversation: LineConversation
) -> tuple[Any, Any, list[Any], _FakeVendor, list[dict[str, Any]]]:
    vendor = _FakeVendor()
    stages, worker, sent, _errors = await _realtime_worker_with_vendor(
        monkeypatch,
        vendor,
        session_id=conversation.id,
        conversation=conversation,
        read_conversation=line.read,
        seed_brain=line.seed,
        on_switch=line.moved,
        on_history_switch=line.history_moved,
    )
    to_app: list[dict[str, Any]] = []
    original = worker.rtvi.push_transport_message

    async def _recording(model: Any, exclude_none: bool = True) -> None:
        to_app.append(model.model_dump(exclude_none=exclude_none))
        await original(model, exclude_none)

    worker.rtvi.push_transport_message = _recording  # type: ignore[method-assign]
    return stages, worker, sent, vendor, to_app


async def _app_sends(worker: Any, message_type: str, data: Any = None) -> None:
    await worker.queue_frame(
        RTVIClientMessageFrame(msg_id=uuid.uuid4().hex, type=message_type, data=data),
        FrameDirection.DOWNSTREAM,
    )


async def _press_and_release(worker: Any, stages: Any, label: str) -> None:
    await worker.queue_frame(_pushed_to_talk("push_to_talk_start", f"{label}-a"))
    # As every press test does: the press reaches the turn signal before the microphone's audio,
    # which the test pushes on its own task from the transport.
    await asyncio.sleep(0.05)
    await _caller_audio(stages, TURN_AUDIO)
    await worker.queue_frame(_pushed_to_talk("push_to_talk_stop", f"{label}-b"))


def _updates(sent: list[Any]) -> list[int]:
    return _indices(sent, realtime_events.SessionUpdateEvent)


def _commits(sent: list[Any]) -> list[int]:
    return _indices(sent, realtime_events.InputAudioBufferCommitEvent)


def _seeded_with(sent: list[Any], words: str) -> list[int]:
    return [
        i
        for i, e in enumerate(sent)
        if isinstance(e, realtime_events.ConversationItemCreateEvent)
        and e.item.content
        and words in (e.item.content[0].text or "")
    ]


def _boundary(stages: Any) -> ChatBoundaryProcessor:
    assert isinstance(stages.chat_boundary, ChatBoundaryProcessor)
    return stages.chat_boundary


async def test_chat_open_moves_the_line_at_the_next_press_with_no_redial(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    line = _Line()
    conversation = LineConversation(HOME)
    conversation.spoken = True
    stages, worker, sent, vendor, _to_app = await _assemble(monkeypatch, line, conversation)

    async def _drive() -> None:
        await _wait_for(lambda: len(_updates(sent)) == 1)
        await _app_sends(worker, "chat_open", {"conversation_id": KEPT.upper()})
        await _wait_for(lambda: line.reads == [KEPT])
        # The boundary alone moves nothing: same vendor session, same conversation.
        assert len(vendor.sockets) == 1
        assert conversation.id == HOME
        assert _boundary(stages).pending == KEPT

        await _press_and_release(worker, stages, "p1")
        await _wait_for(lambda: len(_updates(sent)) == 2)
        await _wait_for(lambda: len(_commits(sent)) == 1)
        await _wait_for(lambda: bool(line.seeded))
        await worker.queue_frame(EndFrame())

    await _run(worker, _drive)

    # One new vendor session, seeded with the kept conversation; the press committed on it.
    assert len(vendor.sockets) == 2
    assert vendor.sockets[0].closed
    first, second = _updates(sent)
    assert [i for i in _seeded_with(sent, KEPT_WORDS) if i > second]
    (commit,) = _commits(sent)
    assert commit > second
    # Every voice turn from here goes to the kept conversation's brain thread (D2).
    assert conversation.id == KEPT
    assert conversation.named
    assert current_session_id(conversation.current_id) == KEPT
    assert line.moves == [(HOME, KEPT, True)]
    assert line.seeded == [(KEPT, [KEPT_WORDS])]
    # History moves once the press is over, not before.
    assert line.history_moves == [(KEPT, True)]
    assert _boundary(stages).pending is None


async def test_a_press_with_no_boundary_is_plain_push_to_talk(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    line = _Line()
    conversation = LineConversation(HOME)
    stages, worker, sent, vendor, to_app = await _assemble(monkeypatch, line, conversation)

    async def _drive() -> None:
        await _wait_for(lambda: len(_updates(sent)) == 1)
        await _press_and_release(worker, stages, "p1")
        await _wait_for(lambda: len(_commits(sent)) == 1)
        await worker.queue_frame(EndFrame())

    await _run(worker, _drive)

    assert len(vendor.sockets) == 1
    assert len(_updates(sent)) == 1
    assert conversation.id == HOME
    assert line.moves == [] and line.history_moves == [] and line.reads == []
    # The one thing the line adds: the app learns the conversation it started (D3).
    assert [m["data"] for m in to_app if m.get("type") == "server-message"] == [
        {"type": CONVERSATION_STARTED_MESSAGE_TYPE, "conversation_id": HOME}
    ]


async def test_chat_close_starts_a_new_conversation_that_is_announced_to_the_app(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    line = _Line()
    conversation = LineConversation(HOME)
    stages, worker, sent, vendor, to_app = await _assemble(monkeypatch, line, conversation)

    def _started() -> list[dict[str, Any]]:
        return [
            m["data"]
            for m in to_app
            if m.get("type") == "server-message"
            and m["data"].get("type") == CONVERSATION_STARTED_MESSAGE_TYPE
        ]

    async def _drive() -> None:
        await _wait_for(lambda: len(_updates(sent)) == 1)
        # Home's first words: the line's own conversation is announced once.
        await _press_and_release(worker, stages, "p1")
        await _wait_for(lambda: len(_commits(sent)) == 1)
        await _wait_for(lambda: len(_started()) == 1)

        await _app_sends(worker, "chat_close")
        await _wait_for(lambda: _boundary(stages).pending == "new")
        await _press_and_release(worker, stages, "p2")
        await _wait_for(lambda: len(_updates(sent)) == 2)
        await _wait_for(lambda: len(_commits(sent)) == 2)
        await _wait_for(lambda: len(_started()) == 2)
        await worker.queue_frame(EndFrame())

    await _run(worker, _drive)

    new = conversation.id
    assert new != HOME and canonical_conversation_id(new) == new
    assert not conversation.named
    assert _started() == [
        {"type": CONVERSATION_STARTED_MESSAGE_TYPE, "conversation_id": HOME},
        {"type": CONVERSATION_STARTED_MESSAGE_TYPE, "conversation_id": new},
    ]
    assert line.moves == [(HOME, new, False)]
    assert line.history_moves == [(new, False)]
    assert line.reads == [] and line.seeded == []


async def test_boundaries_that_change_nothing_move_nothing(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    line = _Line()
    conversation = LineConversation(HOME)  # fresh: nobody has spoken in it
    stages, worker, sent, vendor, _to_app = await _assemble(monkeypatch, line, conversation)

    async def _drive() -> None:
        await _wait_for(lambda: len(_updates(sent)) == 1)
        await _app_sends(worker, "chat_open", {"conversation_id": None})
        await _app_sends(worker, "chat_close")
        await _app_sends(worker, "chat_open", {"conversation_id": HOME})
        await _app_sends(worker, "chat_open", {"conversation_id": "not-an-id"})
        await _press_and_release(worker, stages, "p1")
        await _wait_for(lambda: len(_commits(sent)) == 1)
        await worker.queue_frame(EndFrame())

    await _run(worker, _drive)

    assert len(vendor.sockets) == 1
    assert conversation.id == HOME
    assert line.moves == []


async def test_a_conversation_that_is_not_the_callers_becomes_a_new_one(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    line = _Line(found=False)
    conversation = LineConversation(HOME, named=True)
    stages, worker, sent, vendor, _to_app = await _assemble(monkeypatch, line, conversation)

    async def _drive() -> None:
        await _wait_for(lambda: len(_updates(sent)) == 1)
        await _app_sends(worker, "chat_open", {"conversation_id": KEPT})
        await _wait_for(lambda: line.reads == [KEPT])
        await _press_and_release(worker, stages, "p1")
        await _wait_for(lambda: len(_updates(sent)) == 2)
        await worker.queue_frame(EndFrame())

    await _run(worker, _drive)

    assert conversation.id not in (HOME, KEPT)
    assert not conversation.named
    assert line.moves == [(HOME, conversation.id, False)]
    assert line.seeded == []


# --- D2 through the real offer route: the line's brain thread is its conversation --------------


def _voice_and_history_on(monkeypatch: pytest.MonkeyPatch) -> None:
    from concierge.config import get_settings

    monkeypatch.setenv("CONCIERGE_VOICE_ENABLED", "true")
    monkeypatch.setenv("CONCIERGE_HISTORY_ENABLED", "true")
    get_settings.cache_clear()


async def test_a_new_line_sends_its_turns_to_the_conversation_its_history_records(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """D2: a line's brain session id is a conversation id minted at the first offer, the same id its
    history records into once the client speaks, so the text channel continuing that conversation
    reaches the same brain thread."""
    from tests.unit._history import RecordingHistoryClient
    from tests.unit.test_concierge_history_record import (
        ASKS,
        REPLIES,
        SID,
        _client_says,
        _concierge_says,
        _HistoryVoiceService,
        _until,
    )

    _voice_and_history_on(monkeypatch)
    backend = RecordingHistoryClient()
    service = _HistoryVoiceService(monkeypatch, backend)
    try:
        call = await service.call(sid=SID)
        kwargs = service.stage_kwargs[call]
        line_conversation: LineConversation = kwargs["conversation"]
        assert kwargs["session_id"] == line_conversation.id
        assert canonical_conversation_id(line_conversation.id) == line_conversation.id
        assert not line_conversation.named
        await service.peer(call).come_up()
        observer = service.history_observer(call)
        assert observer is not None
        _concierge_says(observer, "Hi, how can I help?")  # before any client turn: held
        _client_says(observer, ASKS)
        _concierge_says(observer, REPLIES)
        await _until(lambda: len(backend.stored) == 3, "the call's messages were recorded")
    finally:
        await service.aclose()

    assert {a.conversation_id for a in backend.stored.values()} == {line_conversation.id}
    assert [a.speaker for a in backend.stored.values()][0] == "client"


async def test_a_continued_line_is_on_the_conversation_it_continues(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from tests.unit._history import RecordingHistoryClient
    from tests.unit.test_concierge_history_continue import (
        CONVERSATION,
        EARLIER,
        _bearer,
        _offer,
        _service,
    )
    from tests.unit.test_concierge_history_record import _until

    _voice_and_history_on(monkeypatch)
    backend = RecordingHistoryClient(conversations={(CONVERSATION, _bearer()): EARLIER})
    service = _service(monkeypatch, backend)
    try:
        response = await _offer(service, sid="vs_d2_continue", continue_id=CONVERSATION.upper())
        assert response.status_code == 200, response.text
        await _until(lambda: bool(service.ran), "the call ran")
        kwargs = service.stage_kwargs[0]
        line_conversation: LineConversation = kwargs["conversation"]
        assert line_conversation.id == CONVERSATION == kwargs["session_id"]
        assert line_conversation.named
    finally:
        await service.aclose()


# --- the line's history writer across a move: cards stay with their conversation --------------


async def test_a_minted_conversation_records_no_card_before_the_client_speaks() -> None:
    """FR-002 with D2's minted id: the line has an id before the caller's first words, but no
    conversation until them; a card sent before then is dropped with the call."""
    from concierge.transport.history import ConversationHistory, ConversationStart
    from tests.unit._history import RecordingHistoryClient

    backend = RecordingHistoryClient()
    history = ConversationHistory(
        backend, session_id="lease", user_id="u1", start=ConversationStart.minted(HOME)
    )
    history.card_sent({"hold_id": "h-1", "summary": "Book it?"})
    history.assistant_turn("Shall I book it?")
    await history.aclose()
    assert backend.attempts == []


async def test_a_card_its_reply_never_took_stays_in_the_conversation_the_line_left() -> None:
    from concierge.transport.history import ConversationHistory, ConversationStart
    from tests.unit._history import RecordingHistoryClient

    backend = RecordingHistoryClient()
    history = ConversationHistory(
        backend, session_id="lease", user_id="u1", start=ConversationStart.minted(HOME)
    )
    history.user_turn("a haircut at three")
    history.card_sent({"hold_id": "h-1", "summary": "Book a haircut at three?"})
    history.switch_to(KEPT, named=True)  # the press cut the reply that would have taken it
    history.user_turn("and my blow dry?")
    history.card_sent({"hold_id": "h-1", "summary": "Book a haircut at three?"})
    history.assistant_turn("Thursday at nine. Book it?")
    await history.aclose()

    assert backend.cards() == [
        (HOME, "h-1", "Book a haircut at three?"),
        (KEPT, "h-1", "Book a haircut at three?"),
    ]
    assert [(c, speaker) for c, speaker, _ in backend.messages()] == [
        (HOME, "client"),
        (HOME, "concierge"),
        (KEPT, "client"),
        (KEPT, "concierge"),
        (KEPT, "concierge"),
    ]
