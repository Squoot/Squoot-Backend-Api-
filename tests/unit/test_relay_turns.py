"""Relay turns (voice-gateway-relay-only FR-022, FR-023, FR-024, FR-026).

The relay gateway passes the caller's transcript as the turn and judges nothing: it sends facts
(`X-Previous-Reply-Cut`, `X-Transcription-Failed`, `X-Call-Id`) and the brain decides. Every test
here drives the real app over the real graph and stub backend, with a counting model, so a
decision that is only prompted or only unit-tested cannot pass.
"""

from __future__ import annotations

import asyncio
import base64
import json
import time
from typing import Any

import pytest
from fastapi.testclient import TestClient
from langchain_core.messages import AIMessage
from langgraph.checkpoint.memory import InMemorySaver

import concierge.observability.conversation_log as conversation_log_module
from concierge.api import create_app
from concierge.api.relay import (
    REPLY_HEARD_FRACTION,
    ReplyCut,
    ask_to_repeat_sentence,
    parse_reply_cut,
    reply_unheard,
)
from concierge.brain.graph import build_graph
from concierge.brain.prompts import system_message
from concierge.tools.backend import StubBackend
from concierge.voice_greeting import (
    InMemoryVoiceGreetings,
    RedisVoiceGreetings,
    reset_voice_greetings,
)
from tests.unit._a2ui import card_kinds
from tests.unit._helpers import RecordingConversationLog
from tests.unit.test_api import HOLD_CALL, NOW, _events, _jwt

HEADERS = {"Authorization": f"Bearer {_jwt()}", "X-Modality": "voice"}
CUT_40 = {"X-Previous-Reply-Cut": "played_ms=400;total_ms=1000"}
CUT_95 = {"X-Previous-Reply-Cut": "played_ms=950;total_ms=1000"}
CUT_UNKNOWN_TOTAL = {"X-Previous-Reply-Cut": "played_ms=400;total_ms=0"}
FAILED = {"X-Transcription-Failed": "true"}


class CountingModel:
    def __init__(self, responses: list[AIMessage]) -> None:
        self._responses = list(responses)
        self.calls = 0

    async def ainvoke(self, messages: Any, config: Any = None, **kwargs: Any) -> AIMessage:
        self.calls += 1
        if self._responses:
            return self._responses.pop(0)
        return AIMessage(content="Anything else?")


class _Brain:
    def __init__(self, responses: list[AIMessage]) -> None:
        self.model = CountingModel(responses)
        self.factory_calls: list[tuple[Any, list[Any]]] = []

        def factory(tier: Any, tools: list[Any]) -> CountingModel:
            self.factory_calls.append((tier, list(tools)))
            return self.model

        self._factory = factory
        self.backend = StubBackend(now=NOW)
        self.checkpointer = InMemorySaver()
        self.restart()

    def restart(self) -> None:
        """A fresh app and graph over the same checkpoints and backend: another task, or a restart.
        Nothing the old process kept in memory survives."""
        graph = build_graph(
            self.backend, checkpointer=self.checkpointer, model_factory=self._factory
        )
        self.client = TestClient(create_app(graph=graph, backend=self.backend))

    def say(
        self, words: str, headers: dict[str, str] | None = None, session: str = "s1"
    ) -> list[tuple[str, dict]]:
        return _events(
            self.client, HEADERS | (headers or {}), {"session_id": session, "message": words}
        )


@pytest.fixture
def log(monkeypatch: pytest.MonkeyPatch) -> RecordingConversationLog:
    recording = RecordingConversationLog()
    monkeypatch.setattr(conversation_log_module, "_log", recording)
    return recording


def _committed(events: list) -> bool:
    return "BookingSummary" in card_kinds([d for e, d in events if e == "action"])


def _confirm(events: list) -> dict:
    return next(d for e, d in events if e == "confirm")


def _spoken(events: list) -> str:
    return "".join(d["text"] for e, d in events if e == "token")


def _armed() -> tuple[_Brain, dict]:
    brain = _Brain([AIMessage(content="", tool_calls=[HOLD_CALL])])
    return brain, _confirm(brain.say("book a Men's Haircut at 3pm"))


# --- the cut fact: parsing and the 0.9 rule -----------------------------------------------------


def test_the_cut_fact_is_read_from_the_header() -> None:
    assert parse_reply_cut("played_ms=400;total_ms=1000") == ReplyCut(400, 1000)
    assert parse_reply_cut(" played_ms=0 ; total_ms=0 ") == ReplyCut(0, 0)
    assert parse_reply_cut(None) is None


@pytest.mark.parametrize(
    "raw", ["", "garbage", "played_ms=abc;total_ms=1", "played_ms=-5;total_ms=10", "played_ms=4"]
)
def test_a_cut_fact_that_does_not_parse_is_still_a_cut_of_unknown_fraction(raw: str) -> None:
    """A press happened (the header is there). What cannot be read is how much played, and an
    unknown fraction is treated as not heard: the cautious reading."""
    cut = parse_reply_cut(raw)
    assert cut is not None
    assert reply_unheard(cut)


def test_the_threshold_is_a_named_constant_and_overridable() -> None:
    assert REPLY_HEARD_FRACTION == 0.9
    assert reply_unheard(ReplyCut(400, 1000))
    assert reply_unheard(ReplyCut(899, 1000))
    assert not reply_unheard(ReplyCut(900, 1000))
    assert not reply_unheard(ReplyCut(2000, 1000)), "played past the total is heard"
    assert reply_unheard(ReplyCut(400, 0)), "an unknown total is treated as not heard"
    assert not reply_unheard(ReplyCut(400, 1000), threshold=0.4)


# --- TC-016: a readback cut at 40% is restated by the brain --------------------------------------


def test_a_readback_cut_at_forty_percent_is_restated(log: RecordingConversationLog) -> None:
    brain, proposed = _armed()
    assert brain.model.calls == 1

    restated = brain.say("hmm", CUT_40)

    assert not _committed(restated)
    assert {k: v for k, v in _confirm(restated).items() if k != "restated"} == proposed
    assert brain.model.calls == 1, "a restatement must not call the model"
    assert not log.events(event="gate_verdict"), "the words were not read as an answer"
    [event] = log.events(event="gate_restated")
    assert event["reason"] == "reply_cut"
    assert (event["played_ms"], event["total_ms"]) == (400, 1000)
    assert event["hold_id"] == proposed["hold_id"]


def test_a_readback_cut_with_no_known_total_is_restated(log: RecordingConversationLog) -> None:
    brain, proposed = _armed()
    restated = brain.say("hmm", CUT_UNKNOWN_TOTAL)
    assert {k: v for k, v in _confirm(restated).items() if k != "restated"} == proposed
    assert len(log.events(event="gate_restated")) == 1


def test_a_readback_that_played_to_ninety_five_percent_is_heard(
    log: RecordingConversationLog,
) -> None:
    """Heard enough: the caller's words are read as an answer, as any answer is."""
    brain, _ = _armed()
    answered = brain.say("hmm", CUT_95)
    assert not log.events(event="gate_restated")
    [verdict] = log.events(event="gate_verdict")
    assert verdict["verdict"] == "unclear"
    assert not _committed(answered)


def test_a_readback_is_restated_once_per_hold_not_every_press(
    log: RecordingConversationLog,
) -> None:
    """The nine-readbacks loop of 2026-11-27 stays closed under the cut fact."""
    brain, _ = _armed()
    brain.say("hmm", CUT_40)
    again = brain.say("hmm", CUT_40)
    assert len(log.events(event="gate_restated")) == 1
    [verdict] = log.events(event="gate_verdict")
    assert verdict["verdict"] == "unclear"
    assert not _committed(again)


# --- TC-017 / TC-041: a clear yes is never answered with the readback ----------------------------


CUT_MALFORMED = {"X-Previous-Reply-Cut": "garbage"}
UNHEARD_CUTS = [CUT_40, CUT_UNKNOWN_TOTAL, CUT_MALFORMED]


@pytest.mark.parametrize("headers", [None, *UNHEARD_CUTS, CUT_95])
@pytest.mark.parametrize("words", ["yes, go ahead", "yes please book it"])
def test_a_yes_that_says_to_act_proceeds_whatever_the_cut_fact(
    log: RecordingConversationLog, words: str, headers: dict[str, str] | None
) -> None:
    """FR-023: a yes that says to act is never answered with the readback again."""
    brain, _ = _armed()

    answered = brain.say(words, headers)

    assert _committed(answered), f"a clear yes did not proceed: {answered}"
    assert not log.events(event="gate_restated")
    [verdict] = log.events(event="gate_verdict")
    assert (verdict["verdict"], verdict["via"]) == ("yes", "words")
    assert brain.model.calls == 2


@pytest.mark.parametrize("headers", UNHEARD_CUTS, ids=["partly", "no-total", "malformed"])
@pytest.mark.parametrize("words", ["yeah", "Yes", "sure"])
def test_a_bare_yes_over_an_unheard_readback_does_not_commit(
    log: RecordingConversationLog, words: str, headers: dict[str, str]
) -> None:
    """The relaxed reading of a yes applies only to a reply the caller heard (#270). A bare "yeah"
    said over a readback that played 40%, played to an unknown total, or came with a header that
    does not parse may be an answer to the question before: it is restated once, never a booking."""
    brain, proposed = _armed()

    answered = brain.say(words, headers)

    assert not _committed(answered)
    assert {k: v for k, v in _confirm(answered).items() if k != "restated"} == proposed
    [event] = log.events(event="gate_restated")
    assert event["reason"] == "reply_cut"
    assert not log.events(event="gate_verdict")
    assert brain.model.calls == 1  # the readback's own call; nothing for the restatement


@pytest.mark.parametrize("headers", [None, CUT_95])
@pytest.mark.parametrize("words", ["yeah", "Yes", "sure"])
def test_a_bare_yes_over_a_readback_that_was_heard_proceeds(
    log: RecordingConversationLog, words: str, headers: dict[str, str] | None
) -> None:
    brain, _ = _armed()

    answered = brain.say(words, headers)

    assert _committed(answered), f"a yes over a heard readback did not proceed: {answered}"
    assert not log.events(event="gate_restated")


def test_a_bare_yes_after_the_restatement_is_asked_short_not_committed(
    log: RecordingConversationLog,
) -> None:
    """The restatement is once per hold; after it a bare "yeah" over a readback still not heard is
    not consent (#270): one short question is asked in place of the readback."""
    brain, _ = _armed()
    brain.say("yeah", CUT_40)

    answered = brain.say("yeah", CUT_40)

    assert not _committed(answered)
    assert len(log.events(event="gate_restated")) == 1
    assert len(log.events(event="gate_short_question")) == 1
    assert _confirm(answered)["speak"].endswith("Please answer yes or no.")


def test_a_cut_of_a_reply_that_was_not_the_readback_is_not_a_cut_readback(
    log: RecordingConversationLog,
) -> None:
    """The gate stays armed over an ask to repeat (nothing was heard, so it touches no gate). A cut
    fact after THAT turn describes the ask to repeat, not the readback: the readback was heard, so
    the next words answer it (#270). The marker is per process, as the thread's unheard-gate mark."""
    brain, _ = _armed()
    brain.say("", FAILED)

    answered = brain.say("yeah", CUT_40)

    assert _committed(answered), f"a cut of the ask to repeat restated the readback: {answered}"
    assert not log.events(event="gate_restated")


def test_a_cut_is_still_applied_when_nothing_is_known_of_the_previous_reply(
    log: RecordingConversationLog,
) -> None:
    """Another process (or a restart) may have said the readback: with no mark here for the thread,
    the cut fact is applied as before, the cautious reading."""
    brain, proposed = _armed()
    brain.client.app.state.thread_runs._asked.clear()  # type: ignore[attr-defined]

    restated = brain.say("hmm", CUT_40)

    assert {k: v for k, v in _confirm(restated).items() if k != "restated"} == proposed
    assert len(log.events(event="gate_restated")) == 1


def test_a_hedged_yes_over_a_cut_readback_is_not_a_clear_yes(
    log: RecordingConversationLog,
) -> None:
    """Only what classify_confirmation reads as a yes proceeds: "yes but not at that price" is not
    one, so the cut readback is restated and nothing commits."""
    brain, _ = _armed()
    answered = brain.say("yes but not at that price", CUT_40)
    assert not _committed(answered)
    assert len(log.events(event="gate_restated")) == 1


def test_the_gateways_older_barge_in_flag_keeps_its_stricter_reading(
    log: RecordingConversationLog,
) -> None:
    """Compatibility: X-Previous-Turn-Interrupted is a cut of unknown fraction and a bare "yes"
    is still restated over once (test_gate_restate_cap), where the cut fact's yes proceeds."""
    brain, proposed = _armed()
    first = brain.say("yeah", {"X-Previous-Turn-Interrupted": "true"})
    assert not _committed(first)
    assert {k: v for k, v in _confirm(first).items() if k != "restated"} == proposed


# --- TC-018 / TC-042: a failed transcription is one ask to repeat, in the model's words ------------

ASK = "I missed that, could you say it once more?"


def test_a_failed_transcription_is_asked_again_in_the_models_own_words(
    log: RecordingConversationLog,
) -> None:
    """FR-024: the ask is the model's text, from one call: the fast tier, no tools bound, the voice
    prompt first and the short instruction for this case after it."""
    from concierge.brain.repeat_ask import REPEAT_ASK_INSTRUCTION
    from concierge.config import ModelTier

    brain = _Brain([AIMessage(content=ASK)])
    seen: list[Any] = []
    original = brain.model.ainvoke

    async def spy(messages: Any, config: Any = None, **kwargs: Any) -> AIMessage:
        seen.extend(messages)
        return await original(messages, config, **kwargs)

    brain.model.ainvoke = spy  # type: ignore[method-assign]

    events = brain.say("", FAILED)

    assert _spoken(events) == ASK
    assert _spoken(events) != ask_to_repeat_sentence()
    assert [e for e, _ in events] == ["token", "done"]
    assert brain.model.calls == 1, "one model call, not two"
    assert brain.factory_calls == [(ModelTier.FAST, [])], "fast tier, no tools bound"
    assert seen[0] == system_message("voice"), "the voice style rules apply"
    assert REPEAT_ASK_INSTRUCTION in str(seen[-1].content)
    assert log.events(event="transcription_failed")


def test_an_empty_voice_transcript_without_the_header_is_asked_again_too() -> None:
    brain = _Brain([AIMessage(content=ASK)])
    events = brain.say("   ")
    assert _spoken(events) == ASK
    assert brain.model.calls == 1


def test_the_fixed_sentence_is_said_only_when_the_model_call_fails() -> None:
    class Failing(CountingModel):
        async def ainvoke(self, messages: Any, config: Any = None, **kwargs: Any) -> AIMessage:
            self.calls += 1
            raise RuntimeError("provider down")

    brain = _Brain([])
    brain.model = Failing([])

    events = brain.say("", FAILED)

    assert brain.model.calls == 1, "the model was tried"
    assert _spoken(events) == ask_to_repeat_sentence()
    assert [e for e, _ in events] == ["token", "done"]


def test_the_fixed_sentence_is_said_when_the_model_call_times_out(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from concierge.config import get_settings

    class Stuck(CountingModel):
        async def ainvoke(self, messages: Any, config: Any = None, **kwargs: Any) -> AIMessage:
            self.calls += 1
            await asyncio.sleep(30)
            return AIMessage(content=ASK)

    monkeypatch.setenv("CONCIERGE_REPEAT_ASK_TIMEOUT_SECONDS", "0.05")
    get_settings.cache_clear()
    try:
        brain = _Brain([])
        brain.model = Stuck([])
        started = time.monotonic()
        events = brain.say("", FAILED)
        elapsed = time.monotonic() - started
    finally:
        get_settings.cache_clear()

    assert brain.model.calls == 1
    assert _spoken(events) == ask_to_repeat_sentence()
    assert elapsed < 5, "the bound is the setting, not the model's pace"


def test_the_timeout_is_a_named_setting_with_a_default() -> None:
    from concierge.config import Settings

    assert Settings().repeat_ask_timeout_seconds == 3.0


@pytest.mark.parametrize("answer", ["", "   ", "x" * 500])
def test_a_reply_that_is_blank_or_not_one_short_line_is_the_fixed_sentence(answer: str) -> None:
    brain = _Brain([AIMessage(content=answer)])
    assert _spoken(brain.say("", FAILED)) == ask_to_repeat_sentence()


def test_a_failed_transcription_at_an_armed_gate_does_not_resolve_it(
    log: RecordingConversationLog,
) -> None:
    brain, proposed = _armed()
    brain.model._responses.append(AIMessage(content=ASK))

    asked = brain.say("", FAILED)

    assert _spoken(asked) == ASK
    assert not _committed(asked)
    assert "confirm" not in [e for e, _ in asked], "not a restatement: one ask to repeat"
    assert not log.events(event="gate_verdict"), "the empty turn was read as no answer at all"
    assert brain.model.calls == 2, "the hold turn, and the one ask"
    # The gate is exactly as it was: a yes now commits THIS hold.
    assert _committed(brain.say("yes, go ahead"))


def test_a_failed_transcription_never_reads_a_message_it_came_with(
    log: RecordingConversationLog,
) -> None:
    """The header says nothing was heard; words beside it cannot answer a gate."""
    brain, _ = _armed()
    brain.model._responses.append(AIMessage(content=ASK))
    asked = brain.say("yes, go ahead", FAILED)
    assert _spoken(asked) == ASK
    assert not _committed(asked)
    assert not log.events(event="gate_verdict")
    assert brain.model.calls == 2


# --- TC-020: the brain decides the greeting ------------------------------------------------------


class _Clock:
    def __init__(self) -> None:
        self.now = 1_000.0

    def __call__(self) -> float:
        return self.now


@pytest.fixture
def greetings() -> tuple[InMemoryVoiceGreetings, _Clock]:
    clock = _Clock()
    store = InMemoryVoiceGreetings(1800, clock=clock)
    reset_voice_greetings(store)
    return store, clock


def _streaming_client(*texts: str) -> TestClient:
    """An app whose model streams ``texts`` in turn as a real model does, so token events are
    produced."""
    from tests.unit.test_conversation_log_agents import StreamingScriptedModel

    model = StreamingScriptedModel(replies=[AIMessage(content=text) for text in texts])
    backend = StubBackend(now=NOW)
    graph = build_graph(
        backend, checkpointer=InMemorySaver(), model_factory=lambda tier, tools: model
    )
    return TestClient(create_app(graph=graph, backend=backend))


def _named_reply(call_id: str | None, **headers: str) -> str:
    def b64(d: dict) -> str:
        return base64.urlsafe_b64encode(json.dumps(d).encode()).decode().rstrip("=")

    token = f"{b64({'alg': 'none', 'typ': 'JWT'})}.{b64({'sub': 'u1', 'given_name': 'Ann'})}.sig"
    client = _streaming_client("One option came up.")
    extra = {"X-Call-Id": call_id} if call_id else {}
    events = _events(
        client,
        {"Authorization": f"Bearer {token}", "X-Modality": "voice", **extra, **headers},
        {"session_id": "s-greet", "message": "a haircut in London, UK"},
    )
    return _spoken(events)


def test_a_new_call_is_greeted_by_the_brain(greetings: Any) -> None:
    assert _named_reply("call-1") == "Hi Ann, One option came up."


def test_a_second_turn_of_the_same_call_is_not_greeted(greetings: Any) -> None:
    assert _named_reply("call-1").startswith("Hi Ann")
    assert _named_reply("call-1") == "One option came up."


def test_a_call_within_the_window_of_the_last_one_is_not_greeted(greetings: Any) -> None:
    store, clock = greetings
    assert _named_reply("call-1").startswith("Hi Ann")
    clock.now += 600
    assert _named_reply("call-2") == "One option came up."


def test_a_call_after_the_window_is_greeted_again(greetings: Any) -> None:
    store, clock = greetings
    assert _named_reply("call-1").startswith("Hi Ann")
    clock.now += 1801
    assert _named_reply("call-2") == "Hi Ann, One option came up."


def test_a_voice_stage_that_greeted_gets_no_second_hello_and_records_nothing(
    greetings: Any,
) -> None:
    assert _named_reply("call-1", **{"X-Voice-Greeted": "true"}) == "One option came up."
    # Nothing was recorded: the next call is still the user's first.
    assert _named_reply("call-2").startswith("Hi Ann")


def test_a_store_error_means_no_greeting_and_the_turn_still_answers(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    class Broken:
        async def greets(self, user_id: str, call_id: str) -> bool:
            raise ConnectionError("redis down")

    reset_voice_greetings(Broken())  # type: ignore[arg-type]
    assert _named_reply("call-1") == "One option came up."


def test_a_turn_with_no_call_id_keeps_the_first_turn_rule(greetings: Any) -> None:
    """A caller that names no call (text clients, older callers) greets as it always did."""
    assert _named_reply(None) == "Hi Ann, One option came up."


def test_a_failed_transcription_does_not_spend_the_greeting(greetings: Any) -> None:
    def b64(d: dict) -> str:
        return base64.urlsafe_b64encode(json.dumps(d).encode()).decode().rstrip("=")

    token = f"{b64({'alg': 'none', 'typ': 'JWT'})}.{b64({'sub': 'u1', 'given_name': 'Ann'})}.sig"
    headers = {"Authorization": f"Bearer {token}", "X-Modality": "voice", "X-Call-Id": "call-1"}
    client = _streaming_client(ASK, "One option came up.")
    asked = _events(client, headers | FAILED, {"session_id": "s", "message": ""})
    assert _spoken(asked) == ASK, "the ask is not a greeting"
    answered = _events(client, headers, {"session_id": "s", "message": "a haircut in London, UK"})
    assert _spoken(answered) == "Hi Ann, One option came up."


def test_a_first_turn_that_says_nothing_does_not_spend_the_greeting(greetings: Any) -> None:
    """The greeting rides on the reply's first words. A turn with no reply text never sent it, so
    the call's next turn greets: recording it up front spent it on nothing (#270)."""

    def b64(d: dict) -> str:
        return base64.urlsafe_b64encode(json.dumps(d).encode()).decode().rstrip("=")

    token = f"{b64({'alg': 'none', 'typ': 'JWT'})}.{b64({'sub': 'u1', 'given_name': 'Ann'})}.sig"
    headers = {"Authorization": f"Bearer {token}", "X-Modality": "voice", "X-Call-Id": "call-1"}
    client = _streaming_client("", "One option came up.")

    silent = _events(client, headers, {"session_id": "s", "message": "a haircut in London, UK"})
    assert _spoken(silent) == "", "this turn said nothing, so it sent no greeting"
    answered = _events(client, headers, {"session_id": "s", "message": "hello?"})

    assert _spoken(answered) == "Hi Ann, One option came up."


async def test_a_released_greeting_is_as_if_it_was_never_claimed(greetings: Any) -> None:
    store, _ = greetings
    assert await store.greets("u1", "call-1") is True
    await store.release("u1", "call-1")
    # The call is not seen, and the user's window is not started: another call still greets.
    assert await store.greets("u1", "call-2") is True
    assert await store.greets("u1", "call-2") is False


async def test_releasing_leaves_a_window_another_call_started_alone(greetings: Any) -> None:
    store, clock = greetings
    assert await store.greets("u1", "call-1") is True
    clock.now += 1801
    assert await store.greets("u1", "call-2") is True  # a later call, after the window
    await store.release("u1", "call-1")  # call-1's claim is long gone: nothing of call-2's moves
    assert await store.greets("u1", "call-3") is False


async def test_the_redis_store_releases_what_it_recorded() -> None:
    redis = _FakeRedis()
    store = RedisVoiceGreetings(redis, 1800)
    assert await store.greets("u1", "call-1") is True
    await store.release("u1", "call-1")
    assert redis.data == {}
    assert await store.greets("u1", "call-2") is True


async def test_two_turns_of_one_call_cannot_both_greet(greetings: Any) -> None:
    store, _ = greetings
    results = await asyncio.gather(*(store.greets("u1", "call-1") for _ in range(8)))
    assert results.count(True) == 1


async def test_two_calls_of_one_user_cannot_both_greet(greetings: Any) -> None:
    store, _ = greetings
    results = await asyncio.gather(*(store.greets("u1", f"call-{n}") for n in range(8)))
    assert results.count(True) == 1


async def test_a_call_that_outlasts_the_window_is_not_greeted_mid_call(greetings: Any) -> None:
    store, clock = greetings
    assert await store.greets("u1", "call-1")
    clock.now += 4000
    assert not await store.greets("u1", "call-1")


async def test_another_user_is_greeted_independently(greetings: Any) -> None:
    store, _ = greetings
    assert await store.greets("u1", "call-1")
    assert await store.greets("u2", "call-2")


class _FakeRedis:
    """The two Redis calls the greeting store makes, with their real SET NX / EXPIRE meaning."""

    def __init__(self) -> None:
        self.data: dict[str, tuple[str, int]] = {}
        self.expired: list[tuple[str, int]] = []

    async def set(self, key: str, value: str, ex: int | None = None, nx: bool = False) -> Any:
        if nx and key in self.data:
            return None
        assert ex is not None, "a greeting record must expire"
        self.data[key] = (value, ex)
        return True

    async def expire(self, key: str, seconds: int) -> Any:
        self.expired.append((key, seconds))
        return True

    async def delete(self, *keys: str) -> Any:
        return sum(self.data.pop(key, None) is not None for key in keys)


async def test_the_redis_store_records_with_set_nx_under_documented_keys() -> None:
    redis = _FakeRedis()
    store = RedisVoiceGreetings(redis, 1800)

    assert await store.greets("u1", "call-1") is True
    assert await store.greets("u1", "call-1") is False
    assert await store.greets("u1", "call-2") is False

    assert "concierge:voicecall:u1" in redis.data
    assert redis.data["concierge:voicecall:u1"][1] == 1800
    assert "concierge:voicecall-seen:u1:call-1" in redis.data
    # A later call start inside the window slides the window, as the gateway's greeter did.
    assert ("concierge:voicecall:u1", 1800) in redis.expired


async def test_the_redis_store_does_not_greet_mid_call_after_the_window_expired() -> None:
    redis = _FakeRedis()
    store = RedisVoiceGreetings(redis, 1800)
    assert await store.greets("u1", "call-1") is True
    del redis.data["concierge:voicecall:u1"]  # the window ran out while the call went on
    assert await store.greets("u1", "call-1") is False


async def test_the_redis_store_raises_on_an_outage_so_the_turn_can_skip_the_greeting() -> None:
    class Down(_FakeRedis):
        async def set(self, *a: Any, **k: Any) -> Any:
            raise ConnectionError("down")

    with pytest.raises(ConnectionError):
        await RedisVoiceGreetings(Down(), 1800).greets("u1", "call-1")


def test_the_window_is_a_setting_defaulting_to_thirty_minutes(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from concierge.config import Settings

    assert Settings().voice_greeting_window_seconds == 1800
    monkeypatch.setenv("CONCIERGE_VOICE_GREETING_WINDOW_SECONDS", "60")
    assert Settings().voice_greeting_window_seconds == 60
