"""The brain loads a named thread's history itself (`voice-gateway-relay-only`; squoot_AI #272).

A voice turn whose brain thread has nothing in it yet, and whose ``session_id`` names an existing
chat conversation, reads that conversation's messages (with the caller's own bearer) and loads them
as the thread's context before the model runs: the gateway no longer seeds. Every test drives the
real app over the real graph with a fake history client injected (no network).
"""

from __future__ import annotations

import asyncio
import logging
from collections.abc import AsyncIterator
from typing import Any

import pytest
from langchain_core.messages import AIMessage, BaseMessage
from langchain_core.outputs import ChatGenerationChunk

from concierge.conversation_history import (
    CLIENT,
    CONCIERGE,
    ConversationNotFound,
    HistoryMessage,
    HistoryUnavailable,
)
from tests.unit.test_api import _jwt
from tests.unit.test_conversation_log_agents import StreamingScriptedModel
from tests.unit.test_voice_history import (
    CONVERSATION,
    USER,
    VOICE,
    FakeHistory,
    _Brain,
    history_on,  # noqa: F401  (a fixture)
)

OTHER = "7c1d9a52-3e4b-4f60-8a1e-5b2c6d7e8f90"
EARLIER = [
    HistoryMessage(CLIENT, "I want a haircut on Friday"),
    HistoryMessage(CONCIERGE, "Which salon would you like?"),
]
PRIVATE = "my-earlier-private-words-xyzzy"


class ReadingHistory(FakeHistory):
    """The fake with a readable store: ``owner`` is the user whose bearer may read the thread."""

    def __init__(
        self,
        messages: list[HistoryMessage] | None = None,
        *,
        owner: str = USER,
        read_error: Exception | None = None,
        hang: bool = False,
    ) -> None:
        super().__init__()
        self.stored_messages = list(messages if messages is not None else EARLIER)
        self.owner = owner
        self.read_error = read_error
        self.hang = hang
        self.reads: list[tuple[str, str]] = []

    async def read_messages(
        self, conversation_id: str, *, bearer_token: str
    ) -> list[HistoryMessage]:
        self.reads.append((conversation_id, bearer_token))
        if self.hang:
            await asyncio.Event().wait()
        if self.read_error is not None:
            raise self.read_error
        if bearer_token != _jwt(self.owner):
            raise ConversationNotFound(conversation_id)
        return list(self.stored_messages)


class SeeingModel(StreamingScriptedModel):
    """The streaming scripted model, keeping the messages each call was given."""

    seen: list[list[BaseMessage]] = []

    async def _astream(  # type: ignore[override]
        self, messages: Any, stop: Any = None, run_manager: Any = None, **kwargs: Any
    ) -> AsyncIterator[ChatGenerationChunk]:
        self.seen.append(list(messages))
        async for chunk in super()._astream(messages, stop, run_manager, **kwargs):
            yield chunk


def _brain(history: ReadingHistory, replies: int = 3) -> _Brain:
    model = SeeingModel(replies=[AIMessage(content=f"Reply {i}.") for i in range(replies)])
    model.seen = []
    return _Brain([], history, model=model)


def _human_texts(model: SeeingModel, call: int = 0) -> list[str]:
    return [str(m.content) for m in model.seen[call] if m.type == "human"]


def _all_texts(model: SeeingModel, call: int = 0) -> list[str]:
    return [str(m.content) for m in model.seen[call]]


def test_the_first_turn_of_a_named_thread_loads_its_history_before_the_model_runs(
    history_on: None,  # noqa: F811
) -> None:
    history = ReadingHistory()
    with _brain(history) as brain:
        brain.say("make it the second one")
        texts = _all_texts(brain.model, 0)
    assert history.reads == [(CONVERSATION, _jwt(USER))], "read once, with the caller's own bearer"
    assert "I want a haircut on Friday" in texts
    assert "Which salon would you like?" in texts
    assert texts.index("I want a haircut on Friday") < texts.index("make it the second one")


def test_the_history_is_read_once_per_thread_not_every_turn(
    history_on: None,  # noqa: F811
) -> None:
    history = ReadingHistory()
    with _brain(history) as brain:
        brain.say("first")
        brain.say("second")
        brain.say("third")
        second = _all_texts(brain.model, 1)
    assert len(history.reads) == 1
    assert second.count("I want a haircut on Friday") == 1, "told once, not again each turn"


def test_a_thread_that_already_has_turns_is_not_read(history_on: None) -> None:  # noqa: F811
    history = ReadingHistory()
    with _brain(history) as brain:
        brain.say("first")
        history.reads.clear()
        brain.say("second")
    assert history.reads == []


def test_another_users_conversation_is_a_new_thread_and_leaks_nothing(
    history_on: None,  # noqa: F811
) -> None:
    history = ReadingHistory(
        [HistoryMessage(CLIENT, PRIVATE), HistoryMessage(CONCIERGE, PRIVATE)], owner=OTHER
    )
    with _brain(history) as brain:
        events = brain.say("hello there")
        texts = _all_texts(brain.model, 0)
        stored = [r["text"] for r in history.rows.values()]
    assert history.reads == [(CONVERSATION, _jwt(USER))]
    assert not any(PRIVATE in t for t in texts), "the model never sees another user's rows"
    assert any(e == "done" for e, _ in events), "the turn still ran"
    assert not any(PRIVATE in t for t in stored)


def test_a_refused_read_treats_the_thread_as_new_and_titles_it(
    history_on: None,  # noqa: F811
) -> None:
    history = ReadingHistory(owner=OTHER)
    with _brain(history) as brain:
        brain.say("hello there")
        brain.settle()
    assert len(history.titles) == 1, "a thread that is new is titled after its first exchange"


def test_a_loaded_thread_is_not_titled_again(history_on: None) -> None:  # noqa: F811
    history = ReadingHistory()
    with _brain(history) as brain:
        brain.say("make it the second one")
        brain.settle()
    assert history.titles == [], "its conversation already exists and has its title"


@pytest.mark.parametrize(
    "error", [HistoryUnavailable("503"), RuntimeError("boom")], ids=["unavailable", "raised"]
)
def test_a_failed_read_does_not_title_a_conversation_it_could_not_read(
    history_on: None,  # noqa: F811
    error: Exception,
) -> None:
    """A read that failed says nothing about whether the conversation exists. It may be the
    caller's own chat with a title they have, and titling it as new would overwrite that (#272)."""
    history = ReadingHistory(read_error=error)
    with _brain(history) as brain:
        brain.say("hello there")
        brain.settle()
    assert history.titles == []


def test_a_read_that_hangs_does_not_title_the_conversation(
    history_on: None,  # noqa: F811
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("CONCIERGE_HISTORY_LOAD_TIMEOUT_SECONDS", "0.2")
    from concierge.config import get_settings

    get_settings.cache_clear()
    history = ReadingHistory(hang=True)
    with _brain(history) as brain:
        brain.say("hello there")
        brain.settle()
    assert history.titles == []


@pytest.mark.parametrize(
    "error", [HistoryUnavailable("503"), RuntimeError("boom")], ids=["unavailable", "raised"]
)
def test_a_failed_read_never_blocks_the_turn(
    history_on: None,  # noqa: F811
    error: Exception,
    caplog: pytest.LogCaptureFixture,
) -> None:
    history = ReadingHistory(read_error=error)
    with caplog.at_level(logging.INFO):
        with _brain(history) as brain:
            events = brain.say("hello there")
            texts = _all_texts(brain.model, 0)
    assert any(e == "done" for e, _ in events)
    assert "Reply 0." in "".join(d.get("text", "") for e, d in events if e == "token")
    assert "I want a haircut on Friday" not in texts
    assert CONVERSATION in caplog.text, "logged with the conversation id"
    assert type(error).__name__ in caplog.text
    assert PRIVATE not in caplog.text


def test_a_failed_read_is_not_retried_once_the_thread_has_a_turn(
    history_on: None,  # noqa: F811
) -> None:
    """Once per thread: the first turn ran as a new thread, so its state is no longer empty."""
    history = ReadingHistory(read_error=HistoryUnavailable("503"))
    with _brain(history) as brain:
        brain.say("first")
        history.read_error = None
        brain.say("second")
        second = _all_texts(brain.model, 1)
    assert len(history.reads) == 1
    assert "I want a haircut on Friday" not in second


def test_a_read_that_hangs_is_given_up_on_at_the_bound(
    history_on: None,  # noqa: F811
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("CONCIERGE_HISTORY_LOAD_TIMEOUT_SECONDS", "0.2")
    from concierge.config import get_settings

    get_settings.cache_clear()
    history = ReadingHistory(hang=True)
    with _brain(history) as brain:
        events = brain.say("hello there")
    assert any(e == "done" for e, _ in events), "the turn ran after the bound"


def test_the_words_of_a_loaded_thread_are_never_logged(
    history_on: None,  # noqa: F811
    caplog: pytest.LogCaptureFixture,
) -> None:
    history = ReadingHistory([HistoryMessage(CLIENT, PRIVATE), HistoryMessage(CONCIERGE, PRIVATE)])
    with caplog.at_level(logging.DEBUG):
        with _brain(history) as brain:
            brain.say("hello there")
            assert PRIVATE in " ".join(_all_texts(brain.model, 0)), (
                "it was loaded, or this proves nothing"
            )
    assert PRIVATE not in caplog.text


def test_it_is_off_by_default(monkeypatch: pytest.MonkeyPatch) -> None:
    from concierge.config import get_settings

    monkeypatch.delenv("CONCIERGE_HISTORY_ENABLED", raising=False)
    monkeypatch.delenv("CONCIERGE_VOICE_SERVICE_SECRET", raising=False)
    get_settings.cache_clear()
    try:
        history = ReadingHistory()
        with _brain(history) as brain:
            brain.say("hello there")
            texts = _all_texts(brain.model, 0)
        assert history.reads == []
        assert "I want a haircut on Friday" not in texts
    finally:
        get_settings.cache_clear()


def test_a_text_turn_does_not_load_history(history_on: None) -> None:  # noqa: F811
    history = ReadingHistory()
    with _brain(history) as brain:
        brain.say("hello there", base={"Authorization": VOICE["Authorization"]})
    assert history.reads == []


def test_a_session_that_is_not_a_conversation_uuid_is_not_read(
    history_on: None,  # noqa: F811
) -> None:
    history = ReadingHistory()
    with _brain(history) as brain:
        brain.say("hello there", session="not-a-uuid")
    assert history.reads == []


def test_a_delegated_turn_does_not_load_history(history_on: None) -> None:  # noqa: F811
    history = ReadingHistory()
    with _brain(history) as brain:
        brain.say("hello there", headers={"X-Delegated-Request": "true"})
    assert history.reads == []


def test_the_seed_endpoint_still_works(history_on: None) -> None:  # noqa: F811
    history = ReadingHistory()
    with _brain(history) as brain:
        answer = brain.client.post(
            "/v1/session/seed",
            headers={"Authorization": VOICE["Authorization"]},
            json={
                "session_id": CONVERSATION,
                "messages": [{"speaker": "client", "text": "seeded words"}],
            },
        )
        assert answer.json() == {"seeded": True}
        brain.say("hello there")
        texts = _all_texts(brain.model, 0)
    assert "seeded words" in texts
    assert history.reads == [], "a seeded thread has turns, so it is not read"
