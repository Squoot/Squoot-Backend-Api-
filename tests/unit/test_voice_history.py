"""The brain writes a voice call's conversation history, each turn once
(voice-gateway-relay-only FR-025, INV-006; TC-019, TC-039; squoot_AI #272).

The relay gateway no longer writes history, so the brain does, from the same `/v1/chat` stream it
sends the gateway: the caller's transcript as received, the reply as sent, a confirmation card once.
Every test drives the real app over the real graph and stub backend, with a fake history client
injected (no network). The fake keeps rows by message id as squoot_be does, so a repeat of an id
stores nothing and a test can read what history would hold.
"""

from __future__ import annotations

import asyncio
import json
import logging
import time
import uuid
from collections.abc import AsyncIterator
from datetime import UTC, datetime
from typing import Any

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient
from langchain_core.messages import AIMessage
from langchain_core.outputs import ChatGenerationChunk
from langgraph.checkpoint.memory import InMemorySaver

from concierge.api import create_app
from concierge.api.wait_lines import WAIT_LINE
from concierge.brain.graph import build_graph
from concierge.config import get_settings
from concierge.conversation_history import (
    CLIENT,
    CONCIERGE,
    HistoryMessage,
    RecordOutcome,
    card_message_id,
)
from concierge.tools.backend import StubBackend
from tests.unit._a2ui import book
from tests.unit._helpers import RecordingConversationLog
from tests.unit.test_api import HOLD_CALL, NOW, _events, _jwt
from tests.unit.test_conversation_log_agents import StreamingScriptedModel
from tests.unit.test_relay_turns import CUT_40
from tests.unit.test_voice_wait_lines import FakeClock, SlowModel

USER = "3b241101-e2bb-4255-8caf-4136c566a962"
CONVERSATION = "9f0b1c6e-5c0e-4f43-9b6e-6a5d2f0a7c11"
VOICE = {"Authorization": f"Bearer {_jwt(USER)}", "X-Modality": "voice"}
TEXT = {"Authorization": f"Bearer {_jwt(USER)}"}
FAILED = {"X-Transcription-Failed": "true"}
WORDS = "hello there, I want a haircut tomorrow"
BOOK_WORDS = "book a Men's Haircut at 3pm"
"""A booking turn that names the service and the 15:00 time of ``HOLD_CALL`` (the hold guard)."""
SECRET_WORDS = "my-private-words-xyzzy"


class FakeHistory:
    """squoot_be's history routes, in memory: rows by message id, a repeat of an id stores nothing.

    ``script`` steps one call each, before the default (store and answer RECORDED): ``lost`` stores
    the row and answers FAILED (the answer was lost), ``fail`` answers FAILED storing nothing,
    ``refuse`` answers REFUSED, ``raise`` raises, ``hang`` never answers.
    """

    def __init__(self, script: list[str] | None = None) -> None:
        self.rows: dict[str, dict[str, Any]] = {}
        self.attempts: list[dict[str, Any]] = []
        self.titles: list[dict[str, str]] = []
        self.script = list(script or [])
        self.closed = False

    async def record(
        self,
        *,
        session_id: str,
        user_id: str,
        conversation_id: str,
        message_id: str,
        speaker: str,
        text: str,
        spoken_at: datetime,
        hold_id: str | None = None,
        a2ui: list[dict[str, Any]] | None = None,
    ) -> RecordOutcome:
        row = {
            "session_id": session_id,
            "user_id": user_id,
            "conversation_id": conversation_id,
            "message_id": message_id,
            "speaker": speaker,
            "text": text,
            "spoken_at": spoken_at,
            "hold_id": hold_id,
            "a2ui": a2ui,
        }
        self.attempts.append(row)
        step = self.script.pop(0) if self.script else "store"
        if step == "hang":
            await asyncio.Event().wait()
        if step == "raise":
            raise RuntimeError("history is down")
        if step == "fail":
            return RecordOutcome.FAILED
        if step == "refuse":
            return RecordOutcome.REFUSED
        self.rows.setdefault(message_id, row)
        return RecordOutcome.FAILED if step == "lost" else RecordOutcome.RECORDED

    async def set_title(
        self, *, session_id: str, user_id: str, conversation_id: str, title: str
    ) -> bool:
        self.titles.append(
            {
                "session_id": session_id,
                "user_id": user_id,
                "conversation_id": conversation_id,
                "title": title,
            }
        )
        return True

    async def read_messages(
        self, conversation_id: str, *, bearer_token: str
    ) -> list[HistoryMessage]:
        return []

    async def aclose(self) -> None:
        self.closed = True

    def stored(self, speaker: str | None = None, *, card: bool | None = None) -> list[dict]:
        rows = list(self.rows.values())
        if speaker is not None:
            rows = [r for r in rows if r["speaker"] == speaker]
        if card is not None:
            rows = [r for r in rows if (r["hold_id"] is not None) is card]
        return rows


async def _no_sleep(_: float) -> None:
    return None


@pytest.fixture
def history_on(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("CONCIERGE_HISTORY_ENABLED", "true")
    monkeypatch.setenv("CONCIERGE_VOICE_SERVICE_SECRET", "service-secret-for-tests")
    get_settings.cache_clear()
    yield
    get_settings.cache_clear()


class _Brain:
    """The real app over a scripted model, with a fake history client and titler injected."""

    def __init__(
        self,
        responses: list[AIMessage],
        history: FakeHistory | None = None,
        *,
        title: str | None = "Haircut booking for tomorrow",
        model: Any = None,
    ) -> None:
        self.model = model or CountingStreamModel(replies=list(responses))
        self.history = history if history is not None else FakeHistory()
        self.titled: list[tuple[str, str]] = []

        async def titler(words: str, reply: str) -> str | None:
            self.titled.append((words, reply))
            return title

        backend = StubBackend(now=NOW)
        graph = build_graph(
            backend, checkpointer=InMemorySaver(), model_factory=lambda tier, tools: self.model
        )
        self.app: FastAPI = create_app(
            graph=graph, backend=backend, titler=titler, history_client=self.history
        )
        writer = getattr(self.app.state, "voice_history", None)
        if writer is not None:
            writer.sleep = _no_sleep
        self.client = TestClient(self.app)

    def __enter__(self) -> _Brain:
        self.client.__enter__()
        return self

    def __exit__(self, *exc: Any) -> None:
        self.client.__exit__(*exc)

    def say(
        self,
        words: str | None = WORDS,
        headers: dict[str, str] | None = None,
        *,
        base: dict[str, str] = VOICE,
        session: str = CONVERSATION,
        **body: Any,
    ) -> list[tuple[str, dict]]:
        payload: dict[str, Any] = {"session_id": session, **body}
        if words is not None:
            payload["message"] = words
        return _events(self.client, base | (headers or {}), payload)

    def settle(self) -> None:
        """Wait for the history writes the turn left running in the background."""
        writer = self.app.state.voice_history
        self.client.portal.call(writer.drain)  # type: ignore[union-attr]


def _hold(events: list[tuple[str, dict]]) -> dict:
    return next(d for e, d in events if e == "confirm")


class CountingStreamModel(StreamingScriptedModel):
    """The streaming scripted model, counting its model calls."""

    calls: int = 0

    async def _astream(  # type: ignore[override]
        self, messages: Any, stop: Any = None, run_manager: Any = None, **kwargs: Any
    ) -> AsyncIterator[ChatGenerationChunk]:
        self.calls += 1
        async for chunk in super()._astream(messages, stop, run_manager, **kwargs):
            yield chunk


ASK = "what is the price again?"
SIDE_REPLY = "It is sixty-five dollars. Shall I go ahead?"
HOLD_THEN_ANSWER = [AIMessage(content="", tool_calls=[HOLD_CALL]), AIMessage(content=SIDE_REPLY)]
"""A hold, then the model's side answer to a caller who asks instead of saying yes: that turn has
a reply (the answer, as the confirm's ``assistant_reply``) and a card (the open question) both."""


# --- TC-019: a turn with a reply and a card is three rows -----------------------------------------


def test_a_turn_with_a_reply_and_a_card_is_one_caller_row_one_reply_row_one_card_row(
    history_on: None,
) -> None:
    with _Brain(HOLD_THEN_ANSWER) as brain:
        first = _hold(brain.say(BOOK_WORDS))
        brain.settle()
        before = len(brain.history.attempts)
        events = brain.say(ASK)
        brain.settle()
        confirm = _hold(events)
        sent_reply = "".join(d["text"] for e, d in events if e == "token")
        assert confirm["assistant_reply"] == SIDE_REPLY, (
            "the turn must speak, or this proves nothing"
        )
        assert confirm["hold_id"] == first["hold_id"]

        turn = brain.history.attempts[before:]
        assert [(r["speaker"], r["hold_id"] is not None) for r in turn] == [
            (CLIENT, False),
            (CONCIERGE, False),
            (CONCIERGE, True),
        ], "one caller row, one reply row, one card row"
        caller, reply, card = turn
        assert caller["text"] == ASK, "the transcript as received"
        assert caller["session_id"] == uuid.UUID(CONVERSATION).hex
        assert (caller["user_id"], caller["conversation_id"]) == (USER, CONVERSATION)
        assert (
            reply["text"] == (sent_reply + " " + SIDE_REPLY).strip() or reply["text"] == SIDE_REPLY
        )
        assert reply["hold_id"] is None
        assert card["hold_id"] == confirm["hold_id"]
        assert card["text"] == confirm["summary"]
        assert card["message_id"] == card_message_id(CONVERSATION, confirm["hold_id"])
        # The booking question is in the card row only, never in the reply row.
        assert confirm["summary"] not in reply["text"]


def test_the_caller_row_is_the_transcript_as_received(history_on: None) -> None:
    padded = "  Hello,   I want a  haircut  "
    with _Brain([AIMessage(content="Sure.")]) as brain:
        brain.say(padded)
        brain.settle()
        [caller] = brain.history.stored(CLIENT)
        assert caller["text"] == padded


def test_the_rows_go_in_order_caller_reply_card(history_on: None) -> None:
    with _Brain(HOLD_THEN_ANSWER) as brain:
        brain.say(BOOK_WORDS)
        brain.settle()
        before = len(brain.history.attempts)
        brain.say(ASK)
        brain.settle()
        turn = brain.history.attempts[before:]
        order = [(r["speaker"], r["hold_id"] is not None) for r in turn]
        assert order == [(CLIENT, False), (CONCIERGE, False), (CONCIERGE, True)]
        times = [r["spoken_at"] for r in turn]
        assert times == sorted(times)


def test_a_wait_line_is_not_recorded(history_on: None) -> None:
    clock = FakeClock()
    model = SlowModel(replies=[AIMessage(content="Here you go.")], clock=clock, spend=4.0)
    with _Brain([], model=model) as brain:
        brain.app.state.wait_sleep = clock.sleep
        events = brain.say()
        brain.settle()
        assert [d["text"] for e, d in events if e == "say"] == [WAIT_LINE], "the turn did wait"
        texts = [r["text"] for r in brain.history.rows.values()]
        assert not any(WAIT_LINE in text for text in texts)
        assert [r["speaker"] for r in brain.history.attempts] == [CLIENT, CONCIERGE]


# --- failed transcription and taps ----------------------------------------------------------------


def test_a_failed_transcription_records_the_ask_to_repeat_and_no_empty_caller_row(
    history_on: None,
) -> None:
    """Option chosen: the ask-to-repeat IS a reply the caller heard, so it is a reply row; nothing
    was heard from the caller, so there is no caller row (an empty one is refused by squoot_be)."""
    with _Brain([AIMessage(content="Sure."), AIMessage(content="Say that once more?")]) as brain:
        brain.say(WORDS)  # the thread exists, so the reply row has a conversation to join
        brain.settle()
        brain.say("", FAILED)
        brain.settle()
        callers = brain.history.stored(CLIENT)
        assert [r["text"] for r in callers] == [WORDS], "no empty caller row"
        replies = [r["text"] for r in brain.history.stored(CONCIERGE)]
        assert replies[-1] == "Say that once more?", "the ask as the model said it"
        assert brain.model.calls == 1, "the graph ran once; the ask is a call outside it"


def test_a_failed_transcription_with_words_beside_it_records_no_caller_row(
    history_on: None,
) -> None:
    with _Brain([AIMessage(content="Sure.")]) as brain:
        brain.say(WORDS)
        brain.settle()
        brain.say("ignored words", FAILED)
        brain.settle()
        assert [r["text"] for r in brain.history.stored(CLIENT)] == [WORDS]


def test_a_tap_turn_records_no_caller_row_and_records_its_reply(history_on: None) -> None:
    """A tap is the caller's answer, not words: the old gateway wrote no caller row for it, and
    the reply to it is a reply row."""
    with _Brain([AIMessage(content="", tool_calls=[HOLD_CALL])]) as brain:
        proposed = _hold(brain.say(BOOK_WORDS))
        brain.settle()
        before = list(brain.history.attempts)
        brain.say(None, a2ui_action=book(proposed["hold_id"]))
        brain.settle()
        new = brain.history.attempts[len(before) :]
        assert new, "the committed booking's reply is recorded"
        assert CLIENT not in {r["speaker"] for r in new}
        assert all(r["speaker"] == CONCIERGE for r in new)
        assert all(r["text"].strip() for r in new)


# --- TC-039 / INV-006: the 2026-11-30 shape -------------------------------------------------------


def test_the_booking_question_appears_once_over_cut_readback_clear_yes_and_re_ask(
    history_on: None,
) -> None:
    """Readback, cut (press while it plays), a clear yes. The question is asked on turn one and
    restated on turn two with the same hold: history holds it once, and a yes is a caller row."""
    with _Brain([AIMessage(content="", tool_calls=[HOLD_CALL])]) as brain:
        proposed = _hold(brain.say(BOOK_WORDS))
        brain.settle()
        restated = _hold(brain.say("hmm", CUT_40))
        brain.settle()
        assert restated["hold_id"] == proposed["hold_id"]
        brain.say("yes, go ahead")
        brain.settle()

        question = [r for r in brain.history.rows.values() if r["text"] == proposed["summary"]]
        assert len(question) == 1, "the booking question is stored once"
        assert question[0]["hold_id"] == proposed["hold_id"]
        # The re-ask did write it again, under the hold's one id: squoot_be stores that once.
        again = [r for r in brain.history.attempts if r["text"] == proposed["summary"]]
        assert len(again) >= 2
        assert {r["message_id"] for r in again} == {
            card_message_id(CONVERSATION, proposed["hold_id"])
        }
        callers = [r["text"] for r in brain.history.stored(CLIENT)]
        assert callers == [BOOK_WORDS, "hmm", "yes, go ahead"]


def test_each_turn_has_its_own_ids_and_no_two_rows_share_one(history_on: None) -> None:
    with _Brain([AIMessage(content="First."), AIMessage(content="Second.")]) as brain:
        brain.say("one")
        brain.say("two")
        brain.settle()
        ids = [r["message_id"] for r in brain.history.attempts]
        assert len(ids) == 4 and len(set(ids)) == 4
        assert all(uuid.UUID(i) for i in ids)


def test_a_write_retried_after_a_lost_answer_is_stored_once_under_one_id(
    history_on: None,
) -> None:
    """The client row's answer is lost after squoot_be stored it (FAILED), the write goes again
    with the SAME message id and is not stored twice. Fails if a retry mints a new id."""
    history = FakeHistory(["lost"])
    with _Brain([AIMessage(content="Sure.")], history) as brain:
        brain.say()
        brain.settle()
        caller_attempts = [r for r in history.attempts if r["speaker"] == CLIENT]
        assert len(caller_attempts) == 2
        assert caller_attempts[0]["message_id"] == caller_attempts[1]["message_id"]
        assert len(history.stored(CLIENT)) == 1
        assert len(history.stored(CONCIERGE)) == 1


def test_a_write_that_failed_is_retried_and_lands(history_on: None) -> None:
    history = FakeHistory(["fail", "fail"])
    with _Brain([AIMessage(content="Sure.")], history) as brain:
        brain.say()
        brain.settle()
        assert len(history.stored(CLIENT)) == 1
        assert len(history.stored(CONCIERGE)) == 1


def test_a_refused_write_is_not_retried(history_on: None) -> None:
    history = FakeHistory(["refuse"])
    with _Brain([AIMessage(content="Sure.")], history) as brain:
        brain.say()
        brain.settle()
        callers = [r for r in history.attempts if r["speaker"] == CLIENT]
        assert len(callers) == 1, "a 4xx cannot be helped by sending it again"


def test_when_the_caller_row_cannot_be_stored_on_a_new_thread_nothing_else_is_sent(
    history_on: None,
) -> None:
    """squoot_be refuses a concierge row with no conversation, which only a caller row creates."""
    history = FakeHistory(["fail", "fail", "fail"])
    with _Brain([AIMessage(content="Sure.")], history) as brain:
        brain.say()
        brain.settle()
        assert {r["speaker"] for r in history.attempts} == {CLIENT}
        assert not history.titles


# --- who is recorded, and when --------------------------------------------------------------------


def test_nothing_is_recorded_by_default(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("CONCIERGE_HISTORY_ENABLED", raising=False)
    monkeypatch.delenv("CONCIERGE_VOICE_SERVICE_SECRET", raising=False)
    get_settings.cache_clear()
    history = FakeHistory()
    with _Brain([AIMessage(content="Sure.")], history) as brain:
        brain.say()
        assert brain.app.state.voice_history is None
    assert not history.attempts and not history.titles


@pytest.mark.parametrize(
    ("enabled", "secret"), [("true", ""), ("false", "service-secret-for-tests")]
)
def test_it_needs_both_the_flag_and_the_service_secret(
    monkeypatch: pytest.MonkeyPatch, enabled: str, secret: str
) -> None:
    monkeypatch.setenv("CONCIERGE_HISTORY_ENABLED", enabled)
    monkeypatch.setenv("CONCIERGE_VOICE_SERVICE_SECRET", secret)
    get_settings.cache_clear()
    try:
        history = FakeHistory()
        with _Brain([AIMessage(content="Sure.")], history) as brain:
            brain.say()
            assert brain.app.state.voice_history is None
        assert not history.attempts
    finally:
        get_settings.cache_clear()


def test_a_text_turn_is_never_recorded_by_the_brain(history_on: None) -> None:
    """The text channel records its own turns (`textline/`); the brain adds none."""
    with _Brain([AIMessage(content="Sure.")]) as brain:
        brain.say(base=TEXT)
        brain.settle()
        assert not brain.history.attempts and not brain.history.titles


def test_a_delegated_turn_is_not_recorded(history_on: None) -> None:
    """The Python voice service writes its own history and marks its brain calls delegated; the
    brain does not write them a second time."""
    with _Brain([AIMessage(content="Sure.")]) as brain:
        brain.say(headers={"X-Delegated-Request": "true"})
        brain.settle()
        assert not brain.history.attempts


def test_a_session_id_that_is_not_a_uuid_is_not_recorded(history_on: None) -> None:
    with _Brain([AIMessage(content="Sure.")]) as brain:
        brain.say(session="s1")
        brain.settle()
        assert not brain.history.attempts


def test_a_caller_that_is_not_a_uuid_is_not_recorded(history_on: None) -> None:
    with _Brain([AIMessage(content="Sure.")]) as brain:
        brain.say(base={"Authorization": f"Bearer {_jwt('u1')}", "X-Modality": "voice"})
        brain.settle()
        assert not brain.history.attempts


# --- the turn never waits on, and is never broken by, history -------------------------------------


def test_a_history_client_that_never_answers_does_not_hold_the_turn(history_on: None) -> None:
    history = FakeHistory(["hang"])
    with _Brain([AIMessage(content="Sure.")], history) as brain:
        started = time.monotonic()
        events = brain.say()
        took = time.monotonic() - started
        assert history.attempts, "the write was started"
        assert took < 2.0, "the turn did not wait for its history write (which waits 5s to give up)"
        assert [e for e, _ in events][-1] == "done"
        assert "".join(d["text"] for e, d in events if e == "token").endswith("Sure.")


def _history_log(caplog: pytest.LogCaptureFixture) -> str:
    """What the history writer and client logged (not the web server's own debug of every SSE
    chunk, which carries the reply the caller was sent)."""
    return "\n".join(
        r.getMessage()
        for r in caplog.records
        if r.name.startswith(("concierge.api.voice_history", "concierge.conversation_history"))
    )


def test_a_history_client_that_raises_does_not_break_the_turn_or_log_the_words(
    history_on: None, caplog: pytest.LogCaptureFixture
) -> None:
    history = FakeHistory(["raise", "raise", "raise"])
    caplog.set_level(logging.DEBUG)
    with _Brain([AIMessage(content=f"Reply {SECRET_WORDS}.")], history) as brain:
        events = brain.say(f"hello {SECRET_WORDS}")
        brain.settle()
        assert [e for e, _ in events][-1] == "done"
    ours = _history_log(caplog)
    assert ours, "a failed write is logged"
    assert SECRET_WORDS not in ours, "history failures log ids, never text"
    assert CONVERSATION in ours, "...and name the conversation they are about"


def test_a_refused_row_logs_ids_and_no_text(
    history_on: None, caplog: pytest.LogCaptureFixture
) -> None:
    history = FakeHistory(["refuse"])
    caplog.set_level(logging.DEBUG)
    with _Brain([AIMessage(content=f"Reply {SECRET_WORDS}.")], history) as brain:
        brain.say(f"hello {SECRET_WORDS}")
        brain.settle()
    ours = _history_log(caplog)
    assert SECRET_WORDS not in ours
    assert "not recorded" in ours


async def test_a_turn_that_never_ran_records_nothing(history_on: None) -> None:
    """A turn whose wait for the thread gave up said nothing and heard nothing the brain answered:
    its caller row would be a transcript with no turn behind it, so nothing is written."""
    from concierge.api import _recorded_turn
    from concierge.api.events import ChatRequest
    from concierge.api.voice_history import VoiceHistory
    from concierge.observability.conversation_log import ConversationRecorder

    history = FakeHistory()
    writer = VoiceHistory(history, lambda w, r: _none())
    turn = writer.begin(user_id=USER, session_id=CONVERSATION, turn_id="t1", words=WORDS)
    assert turn is not None

    async def busy() -> Any:
        yield {"event": "error", "data": json.dumps({"message": "still finishing"})}

    recorder = ConversationRecorder(
        RecordingConversationLog(), service="agents", channel="voice", session_id="s1"
    )
    request = ChatRequest(session_id=CONVERSATION, message=WORDS)
    stream = _recorded_turn(
        busy(), recorder, request, ran=lambda: False, voice_history=writer, voice_turn=turn
    )
    [event async for event in stream]
    await writer.drain()
    assert not history.attempts

    ran = _recorded_turn(
        busy(), recorder, request, ran=lambda: True, voice_history=writer, voice_turn=turn
    )
    [event async for event in ran]
    await writer.drain()
    assert history.attempts, "the same turn, once it ran, is written"


async def _none() -> None:
    return None


# --- the title ------------------------------------------------------------------------------------


def test_a_new_voice_thread_is_titled_from_its_first_exchange(history_on: None) -> None:
    with _Brain([AIMessage(content="Sure, tomorrow works.")]) as brain:
        events = brain.say()
        brain.settle()
        spoken = "".join(d["text"] for e, d in events if e == "token")
        assert spoken.endswith("Sure, tomorrow works.")
        assert brain.titled == [(WORDS, spoken.strip())]
        [title] = brain.history.titles
        assert title == {
            "session_id": uuid.UUID(CONVERSATION).hex,
            "user_id": USER,
            "conversation_id": CONVERSATION,
            "title": "Haircut booking for tomorrow",
        }


def test_a_thread_is_titled_once_not_every_turn(history_on: None) -> None:
    with _Brain([AIMessage(content="First reply."), AIMessage(content="Second reply.")]) as brain:
        brain.say("one")
        brain.settle()
        brain.say("two")
        brain.settle()
        assert len(brain.history.titles) == 1
        assert len(brain.titled) == 1


def test_a_thread_whose_first_answer_is_only_a_card_is_titled_from_the_summary(
    history_on: None,
) -> None:
    with _Brain([AIMessage(content="", tool_calls=[HOLD_CALL])]) as brain:
        proposed = _hold(brain.say(BOOK_WORDS))
        brain.settle()
        assert brain.titled == [(BOOK_WORDS, proposed["summary"])]
        assert len(brain.history.titles) == 1


@pytest.mark.parametrize("bad", [None, "Haircut", "one two three four five six seven", "x" * 300])
def test_a_title_that_is_not_three_to_six_words_is_not_set(
    history_on: None, bad: str | None
) -> None:
    with _Brain([AIMessage(content="Sure.")], title=bad) as brain:
        brain.say()
        brain.settle()
        assert brain.titled
        assert not brain.history.titles


def test_a_titler_that_raises_leaves_the_turn_and_rows_alone(history_on: None) -> None:
    with _Brain([AIMessage(content="Sure.")]) as brain:

        async def broken(words: str, reply: str) -> str | None:
            raise RuntimeError("model down")

        brain.app.state.titler = broken
        events = brain.say()
        brain.settle()
        assert [e for e, _ in events][-1] == "done"
        assert len(brain.history.rows) == 2
        assert not brain.history.titles


def test_a_failed_transcription_on_a_new_thread_titles_nothing(history_on: None) -> None:
    with _Brain([]) as brain:
        brain.say("", FAILED)
        brain.settle()
        assert not brain.titled and not brain.history.titles


# --- built once, in the lifespan, on app.state ----------------------------------------------------


class _Built(FakeHistory):
    """Stands in for ``HttpHistoryClient`` so the lifespan's own construction is observable."""

    instances: list[_Built] = []  # noqa: RUF012 -- reset by the fixture below

    def __init__(self, base_url: str, *, service_secret: str = "", **kw: Any) -> None:
        super().__init__()
        self.base_url = base_url
        self.service_secret = service_secret
        _Built.instances.append(self)


@pytest.fixture
def built(monkeypatch: pytest.MonkeyPatch) -> list[_Built]:
    import concierge.api as api

    _Built.instances = []
    monkeypatch.setattr(api, "HttpHistoryClient", _Built)
    monkeypatch.setattr(api, "_build_backend", lambda: StubBackend(now=NOW))
    monkeypatch.setenv("CONCIERGE_VOICE_CAPACITY_RELEASE_URL", "http://be.example.test")
    return _Built.instances


async def test_the_history_client_is_built_once_in_the_lifespan_and_kept_on_app_state(
    history_on: None, built: list[_Built]
) -> None:
    import concierge.api as api

    app = api.create_app()
    assert not built, "nothing is built before the lifespan starts"
    async with asyncio.timeout(5), api.lifespan(app):
        writer = app.state.voice_history
        assert writer is not None
        [client] = built
        assert (client.base_url, client.service_secret) == (
            "http://be.example.test",
            "service-secret-for-tests",
        )
        assert app.state.history_client is client
        assert not client.closed
    assert len(built) == 1
    assert client.closed, "closed with the app, like every client built in the lifespan"


async def test_the_lifespan_builds_nothing_while_history_is_off(
    monkeypatch: pytest.MonkeyPatch, built: list[_Built]
) -> None:
    import concierge.api as api

    monkeypatch.delenv("CONCIERGE_HISTORY_ENABLED", raising=False)
    monkeypatch.setenv("CONCIERGE_VOICE_SERVICE_SECRET", "service-secret-for-tests")
    get_settings.cache_clear()
    try:
        app = api.create_app()
        async with asyncio.timeout(5), api.lifespan(app):
            assert app.state.voice_history is None
            assert app.state.history_client is None
        assert not built
    finally:
        get_settings.cache_clear()


async def test_the_lifespan_builds_nothing_without_the_service_secret(
    monkeypatch: pytest.MonkeyPatch, built: list[_Built]
) -> None:
    import concierge.api as api

    monkeypatch.setenv("CONCIERGE_HISTORY_ENABLED", "true")
    monkeypatch.delenv("CONCIERGE_VOICE_SERVICE_SECRET", raising=False)
    get_settings.cache_clear()
    try:
        app = api.create_app()
        async with asyncio.timeout(5), api.lifespan(app):
            assert app.state.voice_history is None
        assert not built
    finally:
        get_settings.cache_clear()


async def test_the_rows_a_turn_left_open_are_finished_before_the_app_stops(
    history_on: None, built: list[_Built]
) -> None:
    import concierge.api as api
    from concierge.api.voice_history import VoiceTurn

    app = api.create_app()
    async with asyncio.timeout(5), api.lifespan(app):
        writer = app.state.voice_history
        writer.sleep = _no_sleep
        turn = VoiceTurn(
            user_id=USER,
            conversation_id=CONVERSATION,
            turn_id=uuid.uuid4().hex,
            words=WORDS,
            started_at=datetime.now(UTC),
        )
        turn.observe({"event": "token", "data": json.dumps({"text": "Sure."})})
        writer.submit(turn)
    [client] = built
    assert [r["speaker"] for r in client.attempts] == [CLIENT, CONCIERGE]
    assert client.closed
    assert not writer.pending


def test_a_turn_the_voice_stage_records_itself_is_not_recorded_again(history_on: None) -> None:
    """The Python voice stage's `submit_gate_answer` is a voice turn that is not delegated, and its
    own writer records the caller's words and the reply: the brain, told so, writes neither a
    second time (#270, INV-006). Without the mark it writes them, as before."""
    with _Brain([AIMessage(content="Sure.")]) as brain:
        brain.say(headers={"X-History-Recorded": "true"})
        brain.settle()
        assert not brain.history.attempts and not brain.history.titles

    with _Brain([AIMessage(content="Sure.")]) as brain:
        brain.say()
        brain.settle()
        assert [r["text"] for r in brain.history.stored(CLIENT)] == [WORDS]
