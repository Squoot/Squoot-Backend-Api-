"""Concierge chat history, the recording half (``concierge-chat-history``, squoot_AI #217).

A voice call records each client turn and each concierge reply to squoot_be, titles a new
conversation after its first exchange, and never lets history break the call:

- TC-002 (FR-002): a call in which the client never spoke makes no record call.
- TC-003 / TC-004 (FR-003/FR-004): client turns and concierge replies are recorded, in order.
- TC-007 (FR-007): a 3-6 word title is set after the first exchange, once.
- TC-028 (INV-003): with history switched off, a call records nothing.
- TC-029 (INV-004): tool calls and results are never messages.
- TC-032 (EC-003): a title that cannot be had leaves the fallback.
- TC-033 (EC-004): a failed record leaves the call alone and logs no text.
- TC-036 (EC-008): a call resumed after a drop records into the same conversation.

The writer is driven through the real observer (``ConversationLogObserver``) with Pipecat's own
frames, the runner through its real offer route and ``_run_voice_session``, and the title through
the real bridge into the real text API. squoot_be is the in-memory double in ``_history``.
"""

from __future__ import annotations

import asyncio
import logging
import uuid
from datetime import UTC, datetime
from typing import Any

import httpx
import pytest
from pipecat.frames.frames import (
    FunctionCallInProgressFrame,
    FunctionCallResultFrame,
    LLMFullResponseEndFrame,
    LLMFullResponseStartFrame,
    TranscriptionFrame,
    TTSTextFrame,
)
from pipecat.processors.frame_processor import FrameDirection

from concierge.api import create_app as create_text_app
from concierge.api.events import TITLE_CLIENT_WORDS_MAX_CHARS, TITLE_REPLY_MAX_CHARS
from concierge.brain.title import normalize_title
from concierge.config import Settings, get_settings
from concierge.conversation_history import (
    CLIENT,
    CONCIERGE,
    TEXT_MAX_CHARS,
    ConversationNotFound,
    HistoryMessage,
    HistoryUnavailable,
    HttpHistoryClient,
    RecordOutcome,
)
from concierge.transport.bridge import BrainBridge
from concierge.transport.conversation_log import ConversationLogObserver
from concierge.transport.history import ConversationHistory, ConversationStart, is_title
from concierge.transport.runner import create_app

from ._helpers import mint_test_artifact, permission_verifier_for_tests
from ._history import RecordingHistoryClient
from .test_vcr_t12_carry_lost_conversation import (
    _CALLER,
    _LOST_SID,
    _NEW_SID,
    _noop_lifespan,
    _settle,
    _until,
    _VoiceService,
)

SID = "0f4c2a9e8b7d4e1fa3c5b6d7e8f90123"
"""A lease sid as squoot_be issues it: 32 lowercase hex."""
USER = "3b9f6c1e-2d4a-4f8b-9c7e-5a1d2e3f4b6c"
"""The verified permission's ``sub``: the client the lease was granted to."""
ASKS = "Can I get a blow dry near the office tomorrow?"
REPLIES = "Sure, I can look for a blow dry near your office tomorrow."
TOOL_ARGS = {"request": "SECRET-TOOL-ARGUMENT blow dry"}
TOOL_RESULT = {"text": "SECRET-TOOL-RESULT three salons"}


@pytest.fixture(autouse=True)
def _clear_settings_cache() -> Any:
    get_settings.cache_clear()
    yield
    get_settings.cache_clear()


def _observer(history: ConversationHistory) -> ConversationLogObserver:
    return ConversationLogObserver(history)


def _client_says(observer: ConversationLogObserver, text: str) -> None:
    observer._observe(  # noqa: SLF001 -- the observer's own entry, as on_push_frame calls it
        TranscriptionFrame(text, "caller", datetime.now(UTC).isoformat()),
        FrameDirection.UPSTREAM,
    )


def _concierge_says(observer: ConversationLogObserver, text: str, *, tools: bool = False) -> None:
    observer._observe(LLMFullResponseStartFrame(), FrameDirection.DOWNSTREAM)  # noqa: SLF001
    if tools:
        observer._observe(  # noqa: SLF001
            FunctionCallInProgressFrame("ask_the_concierge", "tc-1", TOOL_ARGS),
            FrameDirection.DOWNSTREAM,
        )
        observer._observe(  # noqa: SLF001
            FunctionCallResultFrame("ask_the_concierge", "tc-1", TOOL_ARGS, TOOL_RESULT),
            FrameDirection.DOWNSTREAM,
        )
    observer._observe(TTSTextFrame(text, aggregated_by="sentence"), FrameDirection.DOWNSTREAM)  # noqa: SLF001
    observer._observe(LLMFullResponseEndFrame(), FrameDirection.DOWNSTREAM)  # noqa: SLF001


class _Titler:
    def __init__(self, answer: str | None = "Blow dry near the office", *, fails: bool = False):
        self.answer = answer
        self.fails = fails
        self.asked: list[tuple[str, str]] = []

    async def __call__(self, client_words: str, reply: str) -> str | None:
        self.asked.append((client_words, reply))
        if self.fails:
            raise TimeoutError("model timed out")
        return self.answer


# --- the writer ---------------------------------------------------------------------------------


async def test_tc002_a_call_in_which_the_client_never_spoke_records_nothing() -> None:
    """FR-002: a greeting or a reply with no client turn before it starts no conversation."""
    backend = RecordingHistoryClient()
    history = ConversationHistory(backend, session_id=SID, user_id=USER, titler=_Titler())
    observer = _observer(history)

    _concierge_says(observer, "Hi, what can I do for you?")
    observer.finish()
    await history.aclose()

    assert backend.attempts == [], "no record call for a call the client never spoke in"
    assert history.conversation_id is None


async def test_tc003_tc004_client_turns_and_concierge_replies_are_recorded_in_order() -> None:
    """FR-001/FR-003/FR-004/FR-005/FR-006: the conversation id is minted at the client's first
    turn; each message names the lease, its role and when it was said, and they arrive in order."""
    backend = RecordingHistoryClient()
    history = ConversationHistory(backend, session_id=SID, user_id=USER)
    observer = _observer(history)

    _client_says(observer, ASKS)
    _concierge_says(observer, REPLIES)
    _client_says(observer, "The one on King Street.")
    _concierge_says(observer, "Booked in for 9am.")
    observer.finish()
    await history.aclose()

    conversation = history.conversation_id
    assert conversation is not None and str(uuid.UUID(conversation)) == conversation
    assert backend.messages() == [
        (conversation, CLIENT, ASKS),
        (conversation, CONCIERGE, REPLIES),
        (conversation, CLIENT, "The one on King Street."),
        (conversation, CONCIERGE, "Booked in for 9am."),
    ]
    assert {(a.session_id, a.user_id) for a in backend.attempts} == {(SID, USER)}, (
        "every record names the lease and its client"
    )
    times = [a.spoken_at for a in backend.attempts]
    assert all(t.tzinfo is not None for t in times) and times == sorted(times)
    assert len({a.message_id for a in backend.attempts}) == 4, "one id per message"


async def test_ec001_a_retry_sends_the_same_message_id_and_a_refusal_is_not_retried() -> None:
    """EC-001: a record with no answer goes again with the SAME id; a 4xx refusal does not."""
    backend = RecordingHistoryClient(
        outcomes=[RecordOutcome.FAILED, RecordOutcome.RECORDED, RecordOutcome.REFUSED]
    )
    history = ConversationHistory(backend, session_id=SID, user_id=USER, retry_delays=(0.0, 0.0))

    history.user_turn(ASKS)
    history.assistant_turn(REPLIES)
    await history.aclose()

    first, retry, refused = backend.attempts
    assert (first.message_id, first.speaker) == (retry.message_id, CLIENT)
    assert refused.speaker == CONCIERGE and len(backend.attempts) == 3, "a refusal is final"
    assert history.dropped == 1


async def test_tc029_a_turn_with_tool_calls_records_only_the_spoken_text() -> None:
    """INV-004: the delegation's arguments and result never become messages."""
    backend = RecordingHistoryClient()
    history = ConversationHistory(backend, session_id=SID, user_id=USER)
    observer = _observer(history)

    _client_says(observer, ASKS)
    _concierge_says(observer, REPLIES, tools=True)
    observer.finish()
    await history.aclose()

    assert [(role, text) for _, role, text in backend.messages()] == [
        (CLIENT, ASKS),
        (CONCIERGE, REPLIES),
    ]
    stored = " ".join(a.text for a in backend.attempts)
    assert "SECRET-TOOL" not in stored


async def test_tc007_a_new_conversation_is_titled_after_its_first_exchange_once() -> None:
    """FR-007: after the first client turn and the first reply are recorded, a 3-6 word title is
    asked for from them and set; the second exchange asks for none."""
    backend = RecordingHistoryClient()
    titler = _Titler("Blow dry near the office")
    history = ConversationHistory(backend, session_id=SID, user_id=USER, titler=titler)
    observer = _observer(history)

    _client_says(observer, ASKS)
    _concierge_says(observer, REPLIES)
    _client_says(observer, "Tomorrow at nine.")
    _concierge_says(observer, "Booked.")
    await history.aclose()

    assert titler.asked == [(ASKS, REPLIES)]
    assert backend.titles == [(SID, USER, history.conversation_id, "Blow dry near the office")]
    assert 3 <= len(backend.titles[0][3].split()) <= 6


@pytest.mark.parametrize(
    "titler",
    [
        _Titler(fails=True),
        _Titler(None),
        _Titler("Haircut"),
        _Titler("A long sentence that is certainly not any kind of title"),
    ],
    ids=["model-error", "no-title", "too-short", "too-long"],
)
async def test_tc032_without_a_usable_title_the_fallback_stays(titler: _Titler) -> None:
    """EC-003: the model errors, or answers with something that is not 3-6 words: no title is set,
    so squoot_be keeps listing the conversation under the client's first words."""
    backend = RecordingHistoryClient()
    history = ConversationHistory(backend, session_id=SID, user_id=USER, titler=titler)

    history.user_turn(ASKS)
    history.assistant_turn(REPLIES)
    await history.aclose()

    assert titler.asked, "the title was asked for"
    assert backend.titles == []
    assert [role for _, role, _ in backend.messages()] == [CLIENT, CONCIERGE], "still recorded"


async def test_a_continued_conversation_records_into_its_id_and_is_not_retitled() -> None:
    """FR-021: a call that continues a conversation records into it from its first message."""
    backend = RecordingHistoryClient()
    titler = _Titler()
    history = ConversationHistory(
        backend,
        session_id=SID,
        user_id=USER,
        start=ConversationStart.continuing("conv-1"),
        titler=titler,
    )

    history.assistant_turn("Welcome back.")
    history.user_turn("What did I ask for?")
    await history.aclose()

    assert backend.messages() == [
        ("conv-1", CONCIERGE, "Welcome back."),
        ("conv-1", CLIENT, "What did I ask for?"),
    ]
    assert titler.asked == []


async def test_tc033_a_failed_record_leaves_the_call_alone_and_logs_no_text(
    caplog: pytest.LogCaptureFixture,
) -> None:
    """EC-004: squoot_be is down. The observer's calls return at once, nothing raises, and the
    failure is logged with its role and outcome only."""
    backend = RecordingHistoryClient(raises=httpx.ConnectError("backend down"))
    history = ConversationHistory(backend, session_id=SID, user_id=USER, retry_delays=(0.0,))
    observer = _observer(history)
    caplog.set_level(logging.DEBUG)

    _client_says(observer, ASKS)
    _concierge_says(observer, REPLIES)
    await history.aclose()

    assert len(backend.attempts) == 4, "each message tried twice, then dropped"
    assert history.dropped == 2
    logged = " ".join(record.getMessage() for record in caplog.records)
    assert "not recorded" in logged, "the failure is logged"
    assert ASKS not in logged and REPLIES not in logged and "blow dry" not in logged.lower()


async def test_a_backend_that_never_answers_cannot_hold_the_end_of_a_call() -> None:
    """EC-004: the call's end waits for history within its bound and no longer."""

    class _Hanging(RecordingHistoryClient):
        async def record(self, **kwargs: Any) -> RecordOutcome:
            await asyncio.sleep(3600)
            return RecordOutcome.RECORDED

    history = ConversationHistory(_Hanging(), session_id=SID, user_id=USER)
    history.user_turn(ASKS)
    history.assistant_turn(REPLIES)

    await asyncio.wait_for(history.aclose(timeout_seconds=0.05), timeout=2.0)

    assert history.dropped == 2, "the one being sent and the one waiting are counted"


async def test_tc004_a_reply_that_ends_before_the_first_words_are_transcribed_is_kept() -> None:
    """FR-004: the vendor transcribes the caller on its own, so a short reply can end before the
    words it answers arrive. It waits for them, goes out after them, never stamped earlier, and the
    title is asked from the two."""
    backend = RecordingHistoryClient()
    titler = _Titler()
    history = ConversationHistory(backend, session_id=SID, user_id=USER, titler=titler)
    replied_at = datetime(2026, 10, 19, 12, 0, 0, tzinfo=UTC)
    heard_at = datetime(2026, 10, 19, 12, 0, 2, tzinfo=UTC)

    history.assistant_turn(REPLIES, at=replied_at)
    assert history.conversation_id is None, "no conversation before the client's words"
    history.user_turn(ASKS, at=heard_at)
    history.user_turn("Tomorrow at nine.")
    await history.aclose()

    conversation = history.conversation_id
    assert backend.messages() == [
        (conversation, CLIENT, ASKS),
        (conversation, CONCIERGE, REPLIES),
        (conversation, CLIENT, "Tomorrow at nine."),
    ]
    client, reply, _ = backend.attempts
    assert reply.spoken_at == client.spoken_at == heard_at, "after the words it answers"
    assert titler.asked == [(ASKS, REPLIES)]


async def test_a_resumed_conversation_is_titled_once() -> None:
    """EC-008: a call that resumes a lost call before its first reply takes the title over. The
    lost call's own late reply then asks for none, so the conversation is titled once."""
    backend = RecordingHistoryClient()
    lost_titler, new_titler = _Titler("Lost call's title here"), _Titler()
    lost = ConversationHistory(backend, session_id=SID, user_id=USER, titler=lost_titler)
    lost.user_turn(ASKS)

    new = ConversationHistory(
        backend, session_id="1" * 32, user_id=USER, start=lost.resume_start(), titler=new_titler
    )
    lost.assistant_turn("A late reply on the lost line.")
    new.assistant_turn(REPLIES)
    await lost.aclose()
    await new.aclose()

    assert lost_titler.asked == []
    assert new_titler.asked == [(ASKS, REPLIES)]
    assert [t for _, _, _, t in backend.titles] == ["Blow dry near the office"]
    assert {c for c, _, _ in backend.messages()} == {lost.conversation_id}


async def test_what_is_sent_fits_what_squoot_be_stores() -> None:
    """squoot_be stores a message of up to 20,000 characters and a title of up to 200; it refuses
    longer ones (422). A longer message is cut rather than lost; a longer title is no title."""
    backend = RecordingHistoryClient()
    word = "x" * 60
    history = ConversationHistory(
        backend, session_id=SID, user_id=USER, titler=_Titler(" ".join([word] * 4))
    )

    history.user_turn("y" * (TEXT_MAX_CHARS + 500))
    history.assistant_turn(REPLIES)
    await history.aclose()

    assert [len(text) for _, _, text in backend.messages()] == [TEXT_MAX_CHARS, len(REPLIES)]
    assert backend.titles == [], "a 4-word title of 243 characters is not set"
    assert is_title("Blow dry near the office") and not is_title(" ".join([word] * 4))


# --- the HTTP client: the contract's routes and bodies -----------------------------------------


async def test_the_record_and_title_calls_are_the_contracts() -> None:
    """``POST /v1/voice/conversations/messages`` and ``PUT /v1/voice/conversations/{id}/title``,
    authenticated as this service, naming the lease and its client and nothing more: squoot_be
    decodes strictly, so an unknown field is a 422."""
    seen: list[httpx.Request] = []

    def _answer(request: httpx.Request) -> httpx.Response:
        seen.append(request)
        if request.method == "POST":
            return httpx.Response(
                200, json={"conversation_id": "c", "message_id": "m", "created": True}
            )
        return httpx.Response(204)

    client = HttpHistoryClient(
        "http://be.test/",
        service_secret="svc-secret",
        client=httpx.AsyncClient(transport=httpx.MockTransport(_answer)),
    )
    spoken = datetime(2026, 10, 19, 12, 0, 0, 123456, tzinfo=UTC)

    outcome = await client.record(
        session_id=SID,
        user_id=USER,
        conversation_id="c",
        message_id="m",
        speaker=CLIENT,
        text=ASKS,
        spoken_at=spoken,
    )
    titled = await client.set_title(
        session_id=SID, user_id=USER, conversation_id="c", title="Blow dry near me"
    )

    assert outcome is RecordOutcome.RECORDED and titled
    record, title = seen
    assert (record.method, str(record.url)) == (
        "POST",
        "http://be.test/v1/voice/conversations/messages",
    )
    import json

    assert json.loads(record.content) == {
        "session_id": SID,
        "user_id": USER,
        "conversation_id": "c",
        "message_id": "m",
        "role": "client",
        "text": ASKS,
        "spoken_at": "2026-10-19T12:00:00.123456+00:00",
    }
    assert (title.method, str(title.url)) == (
        "PUT",
        "http://be.test/v1/voice/conversations/c/title",
    )
    assert json.loads(title.content) == {
        "session_id": SID,
        "user_id": USER,
        "title": "Blow dry near me",
    }
    for request in seen:
        assert request.headers["X-Voice-Service-Secret"] == "svc-secret"
        assert "authorization" not in request.headers


@pytest.mark.parametrize(
    ("status", "outcome"),
    [
        (200, RecordOutcome.RECORDED),
        (404, RecordOutcome.REFUSED),
        (403, RecordOutcome.REFUSED),
        (422, RecordOutcome.REFUSED),
        (401, RecordOutcome.REFUSED),
        (429, RecordOutcome.FAILED),
        (503, RecordOutcome.FAILED),
    ],
)
async def test_a_record_answer_is_final_unless_squoot_be_was_briefly_unable(
    status: int, outcome: RecordOutcome
) -> None:
    client = HttpHistoryClient(
        "http://be.test",
        client=httpx.AsyncClient(
            transport=httpx.MockTransport(lambda _r: httpx.Response(status, json={}))
        ),
    )
    got = await client.record(
        session_id=SID,
        user_id=USER,
        conversation_id="c",
        message_id="m",
        speaker=CLIENT,
        text=ASKS,
        spoken_at=datetime.now(UTC),
    )
    assert got is outcome


async def test_a_continued_conversation_is_read_as_the_caller() -> None:
    """``GET /v1/me/concierge/conversations/{id}/messages`` with the caller's own bearer and no
    service secret, so squoot_be decides whose it is. 404 is not found (INV-001); any other failure,
    or a body that is not the contract's, is unavailable; items that are not messages are skipped."""
    seen: list[httpx.Request] = []
    answers = iter(
        [
            httpx.Response(
                200,
                json={
                    "conversation": {"id": "c", "title": "t", "last_message_at": "x"},
                    "items": [
                        {"id": "1", "role": "client", "text": f" {ASKS} ", "spoken_at": "x"},
                        {"id": "2", "role": "concierge", "text": REPLIES, "spoken_at": "x"},
                        {"id": "3", "role": "tool", "text": "not a message", "spoken_at": "x"},
                        {"id": "4", "role": "client", "text": "   ", "spoken_at": "x"},
                    ],
                },
            ),
            httpx.Response(404, json={"error": "not found", "code": "conversation_not_found"}),
            httpx.Response(503, json={"error": "unavailable"}),
            httpx.Response(200, json={"items": "not a list"}),
            httpx.Response(200, text="not json"),
        ]
    )

    def _answer(request: httpx.Request) -> httpx.Response:
        seen.append(request)
        return next(answers)

    client = HttpHistoryClient(
        "http://be.test/",
        service_secret="svc-secret",
        client=httpx.AsyncClient(transport=httpx.MockTransport(_answer)),
    )

    messages = await client.read_messages("c-1", bearer_token="client-bearer")
    with pytest.raises(ConversationNotFound):
        await client.read_messages("c-1", bearer_token="client-bearer")
    for _ in range(3):
        with pytest.raises(HistoryUnavailable):
            await client.read_messages("c-1", bearer_token="client-bearer")

    assert messages == [HistoryMessage(CLIENT, ASKS), HistoryMessage(CONCIERGE, REPLIES)]
    for request in seen:
        assert (request.method, str(request.url)) == (
            "GET",
            "http://be.test/v1/me/concierge/conversations/c-1/messages",
        )
        assert request.headers["Authorization"] == "Bearer client-bearer"
        assert "X-Voice-Service-Secret" not in request.headers


# --- the title, through the real bridge and the real text API -----------------------------------


def _jwt(sub: str = "u1") -> str:
    import base64
    import json

    def b64(d: dict[str, Any]) -> str:
        return base64.urlsafe_b64encode(json.dumps(d).encode()).decode().rstrip("=")

    return f"{b64({'alg': 'none', 'typ': 'JWT'})}.{b64({'sub': sub})}.sig"


def _text_api(titler: Any) -> BrainBridge:
    from langgraph.checkpoint.memory import InMemorySaver

    from concierge.brain.graph import build_graph
    from concierge.tools.backend import StubBackend

    backend = StubBackend(now=datetime(2026, 10, 19, 12, 0, tzinfo=UTC))
    graph = build_graph(backend, checkpointer=InMemorySaver(), model_factory=lambda t, tools: None)
    app = create_text_app(graph=graph, backend=backend, titler=titler)
    client = httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://brain.test")
    return BrainBridge("http://brain.test", client=client)


async def test_tc007_the_bridge_asks_the_brain_for_the_title() -> None:
    titler = _Titler("Blow dry near the office")
    bridge = _text_api(titler)

    title = await bridge.title(ASKS, REPLIES, bearer_token=_jwt())

    assert title == "Blow dry near the office"
    assert titler.asked == [(ASKS, REPLIES)]


async def test_tc032_a_title_model_error_is_no_title_not_an_error() -> None:
    bridge = _text_api(_Titler(fails=True))

    assert await bridge.title(ASKS, REPLIES, bearer_token=_jwt()) is None


async def test_a_long_first_reply_still_gets_its_conversation_a_title() -> None:
    """squoot_be stores a reply of up to 20,000 characters; the brain takes less to title from.
    The bridge cuts what it sends, so a long reply is titled rather than refused."""
    titler = _Titler("Blow dry near the office")
    bridge = _text_api(titler)

    title = await bridge.title(ASKS * 200, REPLIES * 300, bearer_token=_jwt())

    assert title == "Blow dry near the office"
    [(words, reply)] = titler.asked
    assert len(words) <= TITLE_CLIENT_WORDS_MAX_CHARS and len(reply) <= TITLE_REPLY_MAX_CHARS


async def test_a_title_spends_one_of_the_callers_turns() -> None:
    """F1: a title is a model call, so the caller's turn allowance bounds it like ``/v1/chat``."""
    from concierge.api.ratelimit import TokenBucketLimiter

    titler = _Titler()
    bridge = _text_api(titler)
    app = bridge._client._transport.app  # type: ignore[attr-defined]  # noqa: SLF001
    app.state.chat_limiter = TokenBucketLimiter(rate_per_minute=1, burst=1)

    first = await bridge._client.post(  # noqa: SLF001
        "/v1/conversation/title",
        json={"client_words": ASKS, "reply": REPLIES},
        headers={"Authorization": f"Bearer {_jwt()}"},
    )
    second = await bridge._client.post(  # noqa: SLF001
        "/v1/conversation/title",
        json={"client_words": ASKS, "reply": REPLIES},
        headers={"Authorization": f"Bearer {_jwt()}"},
    )

    assert (first.status_code, second.status_code) == (200, 429)
    assert len(titler.asked) == 1, "a refused title costs no model call"


async def test_the_title_endpoint_is_only_for_a_signed_in_client() -> None:
    bridge = _text_api(_Titler())
    response = await bridge._client.post(  # noqa: SLF001
        "/v1/conversation/title", json={"client_words": ASKS, "reply": REPLIES}
    )
    assert response.status_code == 401


@pytest.mark.parametrize(
    ("raw", "title"),
    [
        ("Blow dry near the office", "Blow dry near the office"),
        ('"Blow Dry Near The Office."', "Blow Dry Near The Office"),
        ("Title: Move Friday haircut appointment", "Move Friday haircut appointment"),
        (
            "<think>they want a blow dry</think>\nBlow dry tomorrow morning",
            "Blow dry tomorrow morning",
        ),
        ("Blow dry near the office tomorrow at nine", "Blow dry near the office tomorrow"),
        ("Haircut", None),
        ("", None),
        (None, None),
        ("I think the client wants to book a blow dry near their office tomorrow", None),
    ],
)
def test_a_model_answer_becomes_a_3_to_6_word_title_or_none(
    raw: str | None, title: str | None
) -> None:
    assert normalize_title(raw) == title


# --- the runner: switched on per environment, one conversation across a resume ------------------


class _HistoryVoiceService(_VoiceService):
    """The T-12 voice harness with a history client injected and each call's observers kept."""

    def __init__(self, monkeypatch: pytest.MonkeyPatch, backend: RecordingHistoryClient) -> None:
        self.history_backend = backend
        self.observers: list[list[Any] | None] = []
        super().__init__(monkeypatch)
        import pipecat.pipeline.task as task_module

        inner = task_module.PipelineTask
        service = self

        def _task(pipeline: Any, *args: Any, **kwargs: Any) -> Any:
            service.observers.append(kwargs.get("observers"))
            return inner(pipeline, *args, **kwargs)

        monkeypatch.setattr("pipecat.pipeline.task.PipelineTask", _task)

    def instance(self) -> httpx.AsyncClient:
        app = create_app(
            lifespan_=_noop_lifespan,
            permission_verifier=permission_verifier_for_tests(),
            capacity_reporter=self.reporter,
            history_client=self.history_backend,
        )
        app.state.brain_bridge = self.brain
        client = httpx.AsyncClient(
            transport=httpx.ASGITransport(app=app), base_url="http://voice.test"
        )
        self._clients.append(client)
        return client

    def history_observer(self, call: int) -> ConversationLogObserver | None:
        observers = self.observers[call] or []
        found = [o for o in observers if isinstance(o._recorder, ConversationHistory)]  # noqa: SLF001
        return found[0] if found else None


async def test_tc028_with_history_switched_off_a_full_call_records_nothing(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """INV-003: the default. The call runs, no history observer is attached, no record call."""
    monkeypatch.delenv("CONCIERGE_HISTORY_ENABLED", raising=False)
    assert Settings().history_enabled is False, "history is off unless switched on"
    backend = RecordingHistoryClient()
    service = _HistoryVoiceService(monkeypatch, backend)
    try:
        call = await service.call(sid=SID)
        await service.peer(call).come_up()

        assert service.history_observer(call) is None
        service.task(call).ended.set()
        await _until(lambda: bool(service.reporter.reports), "the call ended")
        await _settle()
    finally:
        await service.aclose()

    assert backend.attempts == [] and backend.titles == []


async def test_with_history_on_a_call_records_its_turns_under_its_lease(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """INV-003/INV-005: switched on, the call's own observer records into squoot_be, naming the
    call's lease and the client it was granted to (squoot_be keeps no lease after it ends), and
    what is still queued goes out when the call ends."""
    monkeypatch.setenv("CONCIERGE_HISTORY_ENABLED", "true")
    backend = RecordingHistoryClient()
    service = _HistoryVoiceService(monkeypatch, backend)
    try:
        call = await service.call(sid=SID)
        await service.peer(call).come_up()
        observer = service.history_observer(call)
        assert observer is not None, "a history observer is attached"

        _client_says(observer, ASKS)
        _concierge_says(observer, REPLIES)
        service.task(call).ended.set()
        await _until(lambda: bool(service.reporter.reports), "the call ended")
        await _until(lambda: len(backend.stored) == 2, "the call's messages were recorded")
    finally:
        await service.aclose()

    assert [(a.session_id, a.user_id, a.speaker, a.text) for a in backend.stored.values()] == [
        (SID, _CALLER, CLIENT, ASKS),
        (SID, _CALLER, CONCIERGE, REPLIES),
    ]


async def test_a_call_without_a_lease_records_nothing(monkeypatch: pytest.MonkeyPatch) -> None:
    """INV-005: squoot_be resolves the client from the lease; with none, nothing is recorded."""
    monkeypatch.setenv("CONCIERGE_HISTORY_ENABLED", "true")
    backend = RecordingHistoryClient()
    service = _HistoryVoiceService(monkeypatch, backend)
    try:
        response = await service.client.post(
            "/webrtc/offer",
            json={"sdp": "offer-sdp", "type": "offer"},
            headers={
                "X-Voice-Permission": mint_test_artifact(
                    subject=_CALLER, access_token="bearer-for-caller", jti=uuid.uuid4().hex
                )
            },
        )
        assert response.status_code == 200
        await _until(lambda: bool(service.ran), "the call ran")
        assert service.history_observer(0) is None
    finally:
        await service.aclose()


async def test_tc036_a_call_resumed_after_a_drop_records_into_the_same_conversation(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """EC-008: the line drops mid-conversation and the client redials naming the lost call
    (``X-Voice-Resume-From``). The new call's messages land in the lost call's conversation."""
    monkeypatch.setenv("CONCIERGE_HISTORY_ENABLED", "true")
    backend = RecordingHistoryClient()
    service = _HistoryVoiceService(monkeypatch, backend)
    try:
        lost = await service.call(sid=_LOST_SID)
        await service.peer(lost).come_up()
        lost_observer = service.history_observer(lost)
        assert lost_observer is not None
        _client_says(lost_observer, ASKS)
        await _until(lambda: len(backend.stored) == 1, "the first turn was recorded")
        await service.peer(lost).drop()
        await _settle()

        new = await service.call(sid=_NEW_SID, resume_from=_LOST_SID)
        await service.peer(new).come_up()
        new_observer = service.history_observer(new)
        assert new_observer is not None
        _concierge_says(new_observer, REPLIES)
        _client_says(new_observer, "Make it nine.")
        await _until(lambda: len(backend.stored) == 3, "the resumed call's turns were recorded")
    finally:
        await service.aclose()

    conversations = {conversation for conversation, _, _ in backend.messages()}
    assert len(conversations) == 1, f"one conversation across the drop: {backend.messages()!r}"
    assert [(role, text) for _, role, text in backend.messages()] == [
        (CLIENT, ASKS),
        (CONCIERGE, REPLIES),
        (CLIENT, "Make it nine."),
    ]
    assert {a.session_id for a in backend.attempts} == {_LOST_SID, _NEW_SID}


async def test_an_ended_call_is_remembered_by_its_writer_alone(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """EC-008 keeps an ended call's history writer for the lost-call window, so a call resuming it
    carries its conversation. Only the writer: nothing the entry holds reaches the call's binding,
    which reaches its pipeline, so an ended call's pipeline is not kept for those 10 minutes."""
    from concierge.transport.runner import _CallBinding, _LostCallMemory

    remembered: list[Any] = []
    remember = _LostCallMemory.remember

    def _remember(self: _LostCallMemory, *args: Any) -> Any:
        remembered.append(remember(self, *args))
        return remembered[-1]

    monkeypatch.setattr(_LostCallMemory, "remember", _remember)
    monkeypatch.setenv("CONCIERGE_HISTORY_ENABLED", "true")
    backend = RecordingHistoryClient()
    service = _HistoryVoiceService(monkeypatch, backend)
    try:
        call = await service.call(sid=_LOST_SID)
        await service.peer(call).come_up()
        observer = service.history_observer(call)
        assert observer is not None
        _client_says(observer, ASKS)
        service.task(call).ended.set()
        await _until(lambda: bool(service.reporter.reports), "the call ended")
        await _settle()

        [entry] = remembered
        assert entry.ended_at is not None
        assert entry.history is observer._recorder, "the writer is kept"  # noqa: SLF001
        assert not _reaches(entry, _CallBinding), "and nothing that reaches the call's binding"
    finally:
        await service.aclose()


def _reaches(root: Any, kind: type) -> bool:
    """Whether ``root`` holds, through its attributes, containers and closures, an instance of
    ``kind``. Module globals are not followed: they are not the object's own."""
    import types

    seen: set[int] = set()
    stack = [root]
    while stack:
        obj = stack.pop()
        if id(obj) in seen or isinstance(obj, types.ModuleType | type):
            continue
        seen.add(id(obj))
        if isinstance(obj, kind):
            return True
        if isinstance(obj, types.FunctionType):
            stack.extend(cell.cell_contents for cell in obj.__closure__ or ())
        elif isinstance(obj, types.MethodType):
            stack.append(obj.__self__)
        elif isinstance(obj, dict):
            stack.extend(obj.values())
        elif isinstance(obj, list | tuple | set | frozenset):
            stack.extend(obj)
        elif hasattr(obj, "__dict__"):
            stack.extend(vars(obj).values())
    return False


async def test_a_cancel_during_the_release_still_closes_the_history(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The call's end is cancelled while it releases its lease (a drain, say): its history is
    still flushed and closed, so no writer is left waiting on its queue forever."""
    monkeypatch.setenv("CONCIERGE_HISTORY_ENABLED", "true")
    backend = RecordingHistoryClient()
    service = _HistoryVoiceService(monkeypatch, backend)
    releasing = asyncio.Event()

    async def _hanging_release(_report: Any) -> None:
        releasing.set()
        await asyncio.sleep(3600)

    try:
        call = await service.call(sid=SID)
        await service.peer(call).come_up()
        observer = service.history_observer(call)
        assert observer is not None
        writer = observer._recorder  # noqa: SLF001
        _client_says(observer, ASKS)
        _concierge_says(observer, REPLIES)
        monkeypatch.setattr(service.reporter, "report_ended", _hanging_release)
        session_tasks = service._runner_module._SESSION_TASKS - service._sessions_before  # noqa: SLF001
        service.task(call).ended.set()
        await asyncio.wait_for(releasing.wait(), 2.0)
        for session_task in session_tasks:
            session_task.cancel()
        await asyncio.gather(*session_tasks, return_exceptions=True)

        assert writer._worker is not None and writer._worker.done(), "the writer was closed"  # noqa: SLF001
        assert [text for _, _, text in backend.messages()] == [ASKS, REPLIES]
    finally:
        await service.aclose()


def test_history_is_a_permitted_destination_only_while_it_is_on() -> None:
    """``concierge-pii-egress-controls`` FR-014 (amended 2026-10-19): the history destination is
    squoot_be at the voice service's own base URL, and only while history is on."""
    on = Settings(history_enabled=True, voice_capacity_release_url="http://be.squoot.local:8080")
    off = Settings(history_enabled=False, voice_capacity_release_url="http://be.squoot.local:8080")

    assert on.history_backend_url == "http://be.squoot.local:8080"
    assert on.is_permitted_egress_host("be.squoot.local")
    assert not off.is_permitted_egress_host("be.squoot.local")
