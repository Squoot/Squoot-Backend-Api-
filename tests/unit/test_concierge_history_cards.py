"""Concierge chat history, the booking confirmation card (``concierge-chat-history``, 2026-10-29).

A reopened chat shows the confirmation card with how it ended. The voice stage records the card as
a concierge message that names its hold; squoot_be snapshots the hold with it and keeps the outcome
(``transport/history.py``, ``conversation_history.py``):

- TC-058 (FR-049): one card per hold per conversation, the first time its card is sent, right
  after the reply that asked it and stamped no earlier than it; a re-ask records nothing; any
  action. A wait ack already playing when the card was sent is not that reply.
- TC-059 (FR-049, FR-002): a card whose reply never came goes out at the call's end; none goes
  before the conversation's first client turn, and none at all if the client never spoke.
- TC-060 (FR-049): ``hold_id`` and the confirm summary as ``text`` are in the record body only
  on a card; no hold id and no text on a log line, and none on a voice call-flow step.
- TC-061 (FR-055): a continue seeds neither the realtime model nor the brain thread with a card.

A typed turn's card is the text channel's (``textline/``), tested in ``test_textline.py``.

The writer is driven through the real observer with Pipecat's own frames; the card through the
real ``realtime_stages`` + ``build_pipeline`` and the real brain; the runner through its real offer
route. squoot_be is the in-memory double in ``_history``, or the real HTTP client on a mock wire.
"""

from __future__ import annotations

import json
import logging
from datetime import UTC, datetime, timedelta
from typing import Any

import httpx
import pytest
from pipecat.frames.frames import (
    BotStartedSpeakingFrame,
    BotStoppedSpeakingFrame,
    EndFrame,
    LLMFullResponseEndFrame,
    LLMFullResponseStartFrame,
    TranscriptionFrame,
    TTSTextFrame,
)
from pipecat.processors.frame_processor import FrameDirection
from pipecat.services.openai.realtime import events as realtime_events

from concierge.config import get_settings
from concierge.conversation_history import (
    CLIENT,
    CONCIERGE,
    HistoryMessage,
    HttpHistoryClient,
    RecordOutcome,
)
from concierge.transport.conversation_log import ConversationLogObserver
from concierge.transport.history import ConversationHistory

from ._a2ui import book
from ._helpers import RecordingConversationLog
from ._history import RecordingHistoryClient
from .test_call_flow_log import BOOK_TRANSCRIPT, _flow
from .test_concierge_history_continue import CONVERSATION, _bearer, _offer, _service
from .test_concierge_history_record import ASKS, SID, USER, _HistoryVoiceService
from .test_transport_confirm_card import BOOKED, _app_sends, _assemble, _cards, _says, _the_card
from .test_transport_gate_answer_replays import _bot
from .test_transport_pipeline import _indices, _run, _wait_for
from .test_vcr_t12_carry_lost_conversation import _settle, _until
from .test_vcr_t17_word_for_word_respeak import _vendor_says

HOLD = "6f1c1d2e-8a4b-4c3d-9e5f-0a1b2c3d4e5f"
OTHER_HOLD = "0b7e4a52-91c3-4d2f-8e6a-5c4b3a291807"
SUMMARY = "Blow dry with Mia at Sharp and Co, Thursday 9:00am, $65."
OTHER_SUMMARY = "Move your blow dry to Friday 10:00am with Mia at Sharp and Co."
QUESTION = "Mia has 9am Thursday for $65. Shall I book it?"
T0 = datetime(2026, 10, 29, 12, 0, 0, tzinfo=UTC)


@pytest.fixture(autouse=True)
def _clear_settings_cache() -> Any:
    get_settings.cache_clear()
    yield
    get_settings.cache_clear()


def _at(seconds: float) -> datetime:
    return T0 + timedelta(seconds=seconds)


def _payload(hold_id: str = HOLD, summary: str = SUMMARY, action: str = "create") -> dict[str, Any]:
    """The brain's confirm payload, as its ``confirm`` event carries it (the card the app gets
    carries the hold id only, `concierge-agent-ui` FR-012)."""
    return {
        "type": "confirm_booking",
        "hold_id": hold_id,
        "action": action,
        "summary": summary,
        "expires_at": "2026-10-29T12:05:00+00:00",
    }


def _writer(backend: RecordingHistoryClient) -> tuple[ConversationHistory, ConversationLogObserver]:
    history = ConversationHistory(backend, session_id=SID, user_id=USER)
    return history, ConversationLogObserver(history)


def _client_says(observer: ConversationLogObserver, text: str, at: datetime) -> None:
    observer._observe(  # noqa: SLF001 -- the observer's own entry, as on_push_frame calls it
        TranscriptionFrame(text, "caller", at.isoformat()), FrameDirection.UPSTREAM, at=at
    )


def _response_starts(observer: ConversationLogObserver, at: datetime) -> None:
    observer._observe(LLMFullResponseStartFrame(), FrameDirection.DOWNSTREAM, at=at)  # noqa: SLF001


def _response_ends(observer: ConversationLogObserver, text: str, at: datetime) -> None:
    observer._observe(  # noqa: SLF001
        TTSTextFrame(text, aggregated_by="sentence"), FrameDirection.DOWNSTREAM, at=at
    )
    observer._observe(LLMFullResponseEndFrame(), FrameDirection.DOWNSTREAM, at=at)  # noqa: SLF001


def _concierge_says(
    observer: ConversationLogObserver, text: str, began: datetime, ended: datetime
) -> None:
    _response_starts(observer, began)
    _response_ends(observer, text, ended)


# --- the writer ---------------------------------------------------------------------------------


async def test_tc058_a_card_goes_right_after_the_reply_that_asked_it_once_per_hold() -> None:
    """The card is sent as the brain's result is handed over; the reply that says it ends later.
    The card goes right after it, stamped with it (never earlier: squoot_be orders by when it was
    said). The caller asks the price, the brain re-asks the same hold, its card is sent again:
    nothing new is recorded."""
    backend = RecordingHistoryClient()
    history, observer = _writer(backend)

    _client_says(observer, ASKS, _at(0))
    history.card_sent(_payload(), at=_at(5))
    _concierge_says(observer, QUESTION, _at(6), _at(9))
    _client_says(observer, "How much is it again?", _at(12))
    history.card_sent(_payload(), at=_at(15))
    _concierge_says(observer, "It's $65. Shall I book it?", _at(16), _at(18))
    _client_says(observer, "Yes please.", _at(20))
    _concierge_says(observer, "You're booked.", _at(22), _at(23))
    observer.finish()
    await history.aclose()

    conversation = history.conversation_id
    assert backend.messages() == [
        (conversation, CLIENT, ASKS),
        (conversation, CONCIERGE, QUESTION),
        (conversation, CONCIERGE, SUMMARY),
        (conversation, CLIENT, "How much is it again?"),
        (conversation, CONCIERGE, "It's $65. Shall I book it?"),
        (conversation, CLIENT, "Yes please."),
        (conversation, CONCIERGE, "You're booked."),
    ]
    assert backend.cards() == [(conversation, HOLD, SUMMARY)]
    question, card = backend.attempts[1], backend.attempts[2]
    assert card.spoken_at == question.spoken_at == _at(9), "max(card sent, its reply)"
    assert [a.hold_id for a in backend.attempts].count(None) == 6, "only the card names a hold"


@pytest.mark.parametrize("ack_ended", [4.0, 6.0], ids=["observed-late", "still-playing"])
async def test_tc058_a_reply_that_began_before_the_card_was_sent_did_not_ask_it(
    ack_ended: float,
) -> None:
    """A wait ack (or the agent's own words before its tool call) began before the brain's result
    landed. It ends before the card is sent but is observed after it (the observer has a queue of
    its own), or it is still playing then. Either way the card waits for the reply that says the
    result."""
    backend = RecordingHistoryClient()
    history, observer = _writer(backend)

    _client_says(observer, ASKS, _at(0))
    _response_starts(observer, _at(3))
    history.card_sent(_payload(), at=_at(5))
    _response_ends(observer, "Still on it.", _at(ack_ended))
    _concierge_says(observer, QUESTION, _at(7), _at(10))
    await history.aclose()

    assert [text for _, _, text in backend.messages()] == [ASKS, "Still on it.", QUESTION, SUMMARY]
    assert backend.attempts[3].spoken_at == _at(10)


async def test_tc058_each_hold_gets_its_own_card_after_its_own_reply() -> None:
    """Any action is a card: the caller changes plan at the readback, the first hold is released
    and a reschedule is proposed. Both cards are kept, each after the reply that asked it."""
    backend = RecordingHistoryClient()
    history, observer = _writer(backend)

    _client_says(observer, ASKS, _at(0))
    history.card_sent(_payload(), at=_at(5))
    _concierge_says(observer, QUESTION, _at(6), _at(9))
    _client_says(observer, "Actually, move my Friday one instead.", _at(12))
    history.card_sent(_payload(OTHER_HOLD, OTHER_SUMMARY, "reschedule"), at=_at(15))
    _concierge_says(observer, "Friday 10am works. Shall I move it?", _at(16), _at(19))
    await history.aclose()

    conversation = history.conversation_id
    assert [text for _, _, text in backend.messages()] == [
        ASKS,
        QUESTION,
        SUMMARY,
        "Actually, move my Friday one instead.",
        "Friday 10am works. Shall I move it?",
        OTHER_SUMMARY,
    ]
    assert backend.cards() == [
        (conversation, HOLD, SUMMARY),
        (conversation, OTHER_HOLD, OTHER_SUMMARY),
    ]


async def test_tc059_a_card_whose_reply_never_came_goes_out_when_the_call_ends() -> None:
    """The line drops, or the reply was cut before a word of it was said: the card is still the
    conversation's, stamped when it was sent."""
    backend = RecordingHistoryClient()
    history, observer = _writer(backend)

    _client_says(observer, ASKS, _at(0))
    history.card_sent(_payload(), at=_at(5))
    _concierge_says(observer, "", _at(6), _at(7))
    observer.finish()
    await history.aclose()

    assert backend.cards() == [(history.conversation_id, HOLD, SUMMARY)]
    assert [a.spoken_at for a in backend.attempts] == [_at(0), _at(5)]


async def test_tc059_a_card_flushed_at_the_end_never_sorts_above_a_reply_after_it() -> None:
    """A reply that began before the card was sent and ended after it did not take the card (a
    wait ack, say). When the reply that asked never comes, the card goes out at the end stamped no
    earlier than that reply, so the app never draws it above a reply said after it was sent."""
    backend = RecordingHistoryClient()
    history, observer = _writer(backend)

    _client_says(observer, ASKS, _at(0))
    _response_starts(observer, _at(3))
    history.card_sent(_payload(), at=_at(5))
    _response_ends(observer, "Still on it.", _at(6))
    observer.finish()
    await history.aclose()

    assert [text for _, _, text in backend.messages()] == [ASKS, "Still on it.", SUMMARY]
    ack, card = backend.attempts[1], backend.attempts[2]
    assert card.spoken_at == ack.spoken_at == _at(6)


async def test_tc059_a_card_never_goes_before_the_conversations_first_client_turn() -> None:
    """FR-002: the caller's words are still being transcribed when the card is sent and its reply
    said. Both wait for them, go right after them, never stamped earlier."""
    backend = RecordingHistoryClient()
    history, observer = _writer(backend)

    history.card_sent(_payload(), at=_at(5))
    _concierge_says(observer, QUESTION, _at(6), _at(9))
    assert history.conversation_id is None and backend.attempts == []
    _client_says(observer, ASKS, _at(11))
    await history.aclose()

    conversation = history.conversation_id
    assert backend.messages() == [
        (conversation, CLIENT, ASKS),
        (conversation, CONCIERGE, QUESTION),
        (conversation, CONCIERGE, SUMMARY),
    ]
    assert {a.spoken_at for a in backend.attempts} == {_at(11)}


@pytest.mark.parametrize("replied", [True, False], ids=["with-its-reply", "without-a-reply"])
async def test_tc059_a_card_on_a_call_in_which_the_client_never_spoke_is_dropped_with_it(
    replied: bool,
) -> None:
    """FR-002: no client turn, no conversation, and no record call, card or not."""
    backend = RecordingHistoryClient()
    history, observer = _writer(backend)

    history.card_sent(_payload(), at=_at(5))
    if replied:
        _concierge_says(observer, QUESTION, _at(6), _at(9))
    observer.finish()
    await history.aclose()

    assert backend.attempts == [] and history.conversation_id is None


async def test_a_resumed_call_records_no_second_card_for_the_lost_calls_hold() -> None:
    """EC-008: the line drops right after the card was sent. The lost call puts it out as it
    ends; the resuming call carries the conversation, the brain asks the same hold again on it,
    and no second card is recorded."""
    backend = RecordingHistoryClient()
    lost, lost_observer = _writer(backend)
    _client_says(lost_observer, ASKS, _at(0))
    lost.card_sent(_payload(), at=_at(5))

    new = ConversationHistory(backend, session_id="1" * 32, user_id=USER, start=lost.resume_start())
    new_observer = ConversationLogObserver(new)
    await lost.aclose()
    new.card_sent(_payload(), at=_at(20))
    _concierge_says(new_observer, QUESTION, _at(21), _at(24))
    await new.aclose()

    assert backend.cards() == [(lost.conversation_id, HOLD, SUMMARY)]
    assert [text for _, _, text in backend.messages()] == [ASKS, SUMMARY, QUESTION]


@pytest.mark.parametrize(
    "payload",
    [
        {"hold_id": HOLD, "summary": "   "},
        {"hold_id": HOLD},
        {"summary": SUMMARY},
        {"hold_id": "", "summary": SUMMARY},
        None,
        "not a payload",
    ],
    ids=["blank-summary", "no-summary", "no-hold", "empty-hold", "none", "a-string"],
)
async def test_a_payload_that_is_no_card_records_nothing_and_never_raises(payload: Any) -> None:
    """EC-004: the card is told on the call's own path, so whatever it is given never raises."""
    backend = RecordingHistoryClient()
    history, observer = _writer(backend)

    _client_says(observer, ASKS, _at(0))
    history.card_sent(payload, at=_at(5))
    _concierge_says(observer, QUESTION, _at(6), _at(9))
    await history.aclose()

    assert backend.cards() == []
    assert [text for _, _, text in backend.messages()] == [ASKS, QUESTION]


async def test_tc060_a_card_that_is_not_recorded_is_logged_without_its_hold_or_text(
    caplog: pytest.LogCaptureFixture,
) -> None:
    """EC-004: squoot_be refuses the card. It is dropped, the call carries on, and the log line
    says a card was lost, never which hold nor what it said."""
    backend = RecordingHistoryClient(
        outcomes=[RecordOutcome.RECORDED, RecordOutcome.RECORDED, RecordOutcome.REFUSED]
    )
    history, observer = _writer(backend)
    caplog.set_level(logging.DEBUG)

    _client_says(observer, ASKS, _at(0))
    history.card_sent(_payload(), at=_at(5))
    _concierge_says(observer, QUESTION, _at(6), _at(9))
    await history.aclose()

    assert history.dropped == 1 and backend.cards() == []
    logged = " ".join(record.getMessage() for record in caplog.records)
    assert "a card message" in logged and "not recorded" in logged
    assert HOLD not in logged and SUMMARY not in logged


# --- the HTTP client --------------------------------------------------------------------------


async def test_tc060_only_a_card_names_its_hold_in_the_record_body() -> None:
    """squoot_be decodes strictly: ``hold_id`` is in the body of a card and of nothing else, so
    every other message keeps the body squoot_be has always accepted."""
    seen: list[dict[str, Any]] = []

    def _answer(request: httpx.Request) -> httpx.Response:
        seen.append(json.loads(request.content))
        return httpx.Response(
            200, json={"conversation_id": "c", "message_id": "m", "created": True}
        )

    client = HttpHistoryClient(
        "http://be.test", client=httpx.AsyncClient(transport=httpx.MockTransport(_answer))
    )
    common: dict[str, Any] = {
        "session_id": SID,
        "user_id": USER,
        "conversation_id": "c",
        "spoken_at": _at(0),
    }

    await client.record(message_id="m1", speaker=CONCIERGE, text=SUMMARY, hold_id=HOLD, **common)
    await client.record(message_id="m2", speaker=CONCIERGE, text=QUESTION, **common)
    await client.record(message_id="m3", speaker=CLIENT, text=ASKS, hold_id=None, **common)

    card, reply, words = seen
    assert card["hold_id"] == HOLD and card["role"] == "concierge" and card["text"] == SUMMARY
    assert "hold_id" not in reply and "hold_id" not in words
    assert set(card) - set(reply) == {"hold_id"}

    # The A2UI a message was sent with rides as `a2ui` (squoot_be AUI-4), and only when there is
    # some: a message without cards keeps the body above.
    a2ui = [{"version": "1.0", "deleteSurface": {"surfaceId": "venues-1"}}]
    await client.record(message_id="m4", speaker=CONCIERGE, text=QUESTION, a2ui=a2ui, **common)
    await client.record(message_id="m5", speaker=CONCIERGE, text=QUESTION, a2ui=[], **common)
    with_cards, without = seen[3:]
    assert with_cards["a2ui"] == a2ui and set(with_cards) - set(reply) == {"a2ui"}
    assert set(without) == set(reply)


async def test_tc061_a_continue_reads_past_card_messages() -> None:
    """A message whose ``card`` is not null is a card: its text repeats the question its reply
    asked, so it is not given back to seed a continue. ``card: null`` is an ordinary message."""
    card = {"hold_id": HOLD, "status": "committed", "hold": {"id": HOLD, "status": "committed"}}

    def _answer(_request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200,
            json={
                "items": [
                    {"id": "1", "role": "client", "text": ASKS, "card": None},
                    {"id": "2", "role": "concierge", "text": QUESTION, "card": None},
                    {"id": "3", "role": "concierge", "text": SUMMARY, "card": card},
                    {"id": "4", "role": "client", "text": "Yes please."},
                ]
            },
        )

    client = HttpHistoryClient(
        "http://be.test", client=httpx.AsyncClient(transport=httpx.MockTransport(_answer))
    )

    assert await client.read_messages("c", bearer_token="b") == [
        HistoryMessage(CLIENT, ASKS),
        HistoryMessage(CONCIERGE, QUESTION),
        HistoryMessage(CLIENT, "Yes please."),
    ]


class _HttpReadHistory(RecordingHistoryClient):
    """squoot_be's double for recording, with the continue read through the real HTTP client
    over a read body that has a card in it."""

    def __init__(self, items: list[dict[str, Any]]) -> None:
        super().__init__()
        self._http = HttpHistoryClient(
            "http://be.test",
            client=httpx.AsyncClient(
                transport=httpx.MockTransport(lambda _r: httpx.Response(200, json={"items": items}))
            ),
        )

    async def read_messages(
        self, conversation_id: str, *, bearer_token: str
    ) -> list[HistoryMessage]:
        self.reads.append((conversation_id, bearer_token))
        return await self._http.read_messages(conversation_id, bearer_token=bearer_token)


async def test_tc061_a_continued_call_is_not_seeded_with_card_messages(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """FR-020 through the real offer route: neither the realtime model nor the brain thread is
    given the card's text, only the conversation's words."""
    monkeypatch.setenv("CONCIERGE_HISTORY_ENABLED", "true")
    card = {"hold_id": HOLD, "status": "committed", "hold": {"id": HOLD}}
    backend = _HttpReadHistory(
        [
            {"id": "1", "role": "client", "text": ASKS, "card": None},
            {"id": "2", "role": "concierge", "text": QUESTION, "card": None},
            {"id": "3", "role": "concierge", "text": SUMMARY, "card": card},
            {"id": "4", "role": "client", "text": "Yes please.", "card": None},
            {"id": "5", "role": "concierge", "text": BOOKED, "card": None},
        ]
    )
    service = _service(monkeypatch, backend)
    words = [
        HistoryMessage(CLIENT, ASKS),
        HistoryMessage(CONCIERGE, QUESTION),
        HistoryMessage(CLIENT, "Yes please."),
        HistoryMessage(CONCIERGE, BOOKED),
    ]
    try:
        response = await _offer(service, sid="vs_continue_card", continue_id=CONVERSATION)
        assert response.status_code == 200, response.text
        await _until(lambda: bool(service.ran), "the call ran")

        assert backend.reads == [(CONVERSATION, _bearer())]
        assert list(service.stage_kwargs[0]["continued"]) == words
        [(_, _, seeded)] = service.brain.seeds
        assert seeded == words
    finally:
        await service.aclose()


# --- the runner: the call's own writer hears its cards ------------------------------------------


async def test_a_call_with_history_on_records_the_cards_its_app_is_sent(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The runner gives the card stage the call's own history writer, the one its observer
    records the turns into, so the card lands in the call's conversation under its lease."""
    monkeypatch.setenv("CONCIERGE_HISTORY_ENABLED", "true")
    backend = RecordingHistoryClient()
    service = _HistoryVoiceService(monkeypatch, backend)
    try:
        call = await service.call(sid=SID)
        await service.peer(call).come_up()
        observer = service.history_observer(call)
        assert observer is not None
        card_sent = service.stage_kwargs[call]["card_sent"]
        assert card_sent.__self__ is observer._recorder  # noqa: SLF001

        _client_says(observer, ASKS, _at(0))
        card_sent(_payload(), at=_at(5))
        _concierge_says(observer, QUESTION, _at(6), _at(9))
        service.task(call).ended.set()
        await _until(lambda: len(backend.stored) == 3, "the call's messages were recorded")
    finally:
        await service.aclose()

    [card] = [a for a in backend.stored.values() if a.hold_id is not None]
    assert (card.session_id, card.hold_id, card.text) == (SID, HOLD, SUMMARY)


async def test_with_history_off_the_card_stage_is_given_no_writer(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.delenv("CONCIERGE_HISTORY_ENABLED", raising=False)
    service = _HistoryVoiceService(monkeypatch, RecordingHistoryClient())
    try:
        call = await service.call(sid=SID)
        assert service.stage_kwargs[call]["card_sent"] is None
        service.task(call).ended.set()
        await _settle()
    finally:
        await service.aclose()


# --- the real assembly: the card the app is sent is the card history records ---------------------


async def test_tc058_tc060_the_card_the_app_is_sent_is_recorded_after_its_reply(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    """The real pipeline and the real brain, with the call's history observing it. The caller asks
    for a haircut, the brain proposes a hold, its card goes to the app and to history, the vendor
    says the question; the caller taps Confirm and the booking is said. History holds the caller's
    words, the question, the card (the brain's own summary and hold) and the booking, in that
    order. No hold id reaches a log line of the voice stage or a voice call-flow step."""
    log = RecordingConversationLog()
    backend = RecordingHistoryClient()
    history = ConversationHistory(backend, session_id=SID, user_id=USER)
    call, _brain, to_app = await _assemble(monkeypatch, log, card_sent=history.card_sent)
    call.worker.add_observer(ConversationLogObserver(history))
    caplog.set_level(logging.DEBUG)
    spoken: list[str] = []

    async def _drive() -> None:
        question = await call.book()
        hold_id = await _the_card(to_app)
        spoken.append(question)
        await _bot(call, BotStartedSpeakingFrame)
        _vendor_says(call.socket, "r-said-0", question)
        await _bot(call, BotStoppedSpeakingFrame)
        await _wait_for(lambda: len(backend.stored) == 3)

        await _app_sends(call, "a2ui_action", book(hold_id), "tap-1")
        await _wait_for(lambda: bool(_says(call.sent, BOOKED)))
        await _bot(call, BotStartedSpeakingFrame)
        _vendor_says(call.socket, "r-said-tap", BOOKED)
        await _bot(call, BotStoppedSpeakingFrame)
        await _wait_for(lambda: len(backend.stored) == 4)
        await call.worker.queue_frame(EndFrame())

    await _run(call.worker, _drive)
    await history.aclose()

    [sent_hold] = [hold for kind, hold in _cards(to_app) if kind == "confirm"]
    conversation = history.conversation_id
    # History records the card with the brain's own summary, for the hold the app was sent.
    [(card_conversation, card_hold, summary)] = backend.cards()
    assert (card_conversation, card_hold) == (conversation, sent_hold) and summary
    sent = {"hold_id": sent_hold, "summary": summary}
    assert backend.messages() == [
        (conversation, CLIENT, BOOK_TRANSCRIPT),
        (conversation, CONCIERGE, spoken[0]),
        (conversation, CONCIERGE, sent["summary"]),
        (conversation, CONCIERGE, BOOKED),
    ]
    voice_lines = [
        record.getMessage()
        for record in caplog.records
        if record.name.startswith(("concierge.transport", "concierge.conversation_history"))
    ]
    assert voice_lines, "the voice stage logged"
    for line in voice_lines:
        assert sent["hold_id"] not in line, line
    for record in _flow(log, "voice"):
        assert sent["hold_id"] not in str(record), record


async def test_a_card_for_a_result_that_will_not_be_said_is_not_recorded(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A cancelled exchange's result is never said and its card is never sent: history takes no
    card from it. A hold asked by a result that is said, and asked again, is recorded once."""
    log = RecordingConversationLog()
    backend = RecordingHistoryClient()
    history = ConversationHistory(backend, session_id=SID, user_id=USER)
    call, _brain, to_app = await _assemble(monkeypatch, log, card_sent=history.card_sent)
    history.user_turn(ASKS, at=_at(0))
    card_stage = call.stages.confirm_card

    async def _drive() -> None:
        await _wait_for(lambda: bool(_indices(call.sent, realtime_events.SessionUpdateEvent)))
        card_stage.gate_asked(_payload(OTHER_HOLD, OTHER_SUMMARY), False)
        await _settle()
        assert not [c for c in _cards(to_app) if c[0] == "confirm"]
        card_stage.gate_asked(_payload(), True)
        card_stage.gate_asked(_payload(), True)
        await _wait_for(lambda: bool(_cards(to_app)))
        await call.worker.queue_frame(EndFrame())

    await _run(call.worker, _drive)
    await history.aclose()

    assert [kind for kind, _ in _cards(to_app)].count("confirm") == 2
    assert backend.cards() == [(history.conversation_id, HOLD, SUMMARY)]
