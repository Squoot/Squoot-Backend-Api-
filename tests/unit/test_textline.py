"""The concierge text channel (``concierge.textline``): ``POST /v1/concierge/messages`` on the voice
service, through the real voice app.

Typing is its own HTTPS request with a streamed reply. It is authenticated by the caller's own
bearer (``GET /v1/auth/me``, cached), never by a voice permission, and takes no voice lease. Its
turn is one brain turn on the conversation's brain thread, the thread a voice line on the same
conversation uses (D2), and both sides of it go to history.
"""

from __future__ import annotations

import asyncio
import base64
import json
import time
import uuid
from collections.abc import AsyncIterator
from datetime import UTC, datetime
from typing import Any

import httpx
import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient
from langchain_core.messages import AIMessage
from langgraph.checkpoint.memory import InMemorySaver

from concierge.agent_ui import envelope
from concierge.agent_ui.cards import confirm_card, venue_list
from concierge.api import create_app as create_brain_app
from concierge.api.events import EventType
from concierge.brain.graph import build_graph
from concierge.config import get_settings
from concierge.conversation_history import CLIENT, CONCIERGE, HistoryMessage, card_message_id
from concierge.textline import BearerValidator
from concierge.textline.channel import (
    NS_TEXT_REPLY,
    TextChannel,
    TextChannelError,
    TextRequest,
    TurnHints,
)
from concierge.tools.backend import StubBackend
from concierge.tools.principal import Principal
from concierge.transport.bridge import (
    BrainBridge,
    BrainBusy,
    BrainUnauthorized,
    BridgeEvent,
    StreamDropped,
)
from concierge.transport.history import ConversationHistory, ConversationStart
from concierge.transport.runner import create_app

from ._a2ui import CAPS, book, card_kinds
from ._helpers import permission_verifier_for_tests
from ._history import Attempt, RecordingHistoryClient
from .test_conversation_log_agents import StreamingScriptedModel
from .test_transport_pipeline import _GATE_HOLD_CALL, _GATE_NOW, _gate_jwt

CALLER = "0b9a7a52-5d0e-4c43-8f0b-5d6f3c1d2e01"
REPLY = "Sharp and Co on King Street has 9am."
QUESTION_SUMMARY = "Book a Men's Haircut at Sharp and Co at 9am?"
TITLE = "Haircut at Sharp and Co"
BOOKED = "You're booked with Geoffrey at three."


def _jwt(sub: str = CALLER, exp: float | None = None) -> str:
    def b64(d: dict[str, Any]) -> str:
        return base64.urlsafe_b64encode(json.dumps(d).encode()).decode().rstrip("=")

    claims: dict[str, Any] = {"sub": sub}
    if exp is not None:
        claims["exp"] = exp
    return f"{b64({'alg': 'none', 'typ': 'JWT'})}.{b64(claims)}.sig"


@pytest.fixture(autouse=True)
def _clear_settings_cache() -> Any:
    get_settings.cache_clear()
    yield
    get_settings.cache_clear()


class _SquootBe:
    """squoot_be's ``GET /v1/auth/me``: the account of each token it knows, 401 for any other."""

    def __init__(self, accounts: dict[str, str] | None = None) -> None:
        self.accounts = accounts if accounts is not None else {}
        self.calls = 0

    def handle(self, request: httpx.Request) -> httpx.Response:
        assert request.url.path == "/v1/auth/me"
        self.calls += 1
        token = request.headers.get("authorization", "").removeprefix("Bearer ")
        account = self.accounts.get(token)
        if account is None:
            return httpx.Response(401, json={"code": "unauthorized"})
        return httpx.Response(200, json={"id": account, "onboarding": "complete"})

    def validator(self) -> BearerValidator:
        return BearerValidator(
            "http://be.test", client=httpx.AsyncClient(transport=httpx.MockTransport(self.handle))
        )


class _Brain:
    """The brain over the bridge: one script of events per turn, every call recorded."""

    def __init__(
        self,
        *scripts: list[tuple[EventType, dict[str, Any]]],
        delay: float = 0.0,
        raises: Exception | None = None,
        title: str | None = TITLE,
    ) -> None:
        self.scripts = list(scripts)
        self.delay = delay
        self.raises = raises
        self.title_text = title
        self.calls: list[dict[str, Any]] = []
        self.seeded: list[tuple[str, list[HistoryMessage]]] = []
        self.ended: list[str] = []

    async def iter_turn(self, session_id: str, **kwargs: Any) -> AsyncIterator[BridgeEvent]:
        self.calls.append({"session_id": session_id, **kwargs})
        if self.delay:
            await asyncio.sleep(self.delay)
        if self.raises is not None:
            raise self.raises
        script = self.scripts.pop(0) if self.scripts else [(EventType.DONE, {})]
        for kind, data in script:
            yield BridgeEvent(
                kind, {"session_id": session_id, **data} if kind is EventType.DONE else data
            )

    async def seed_thread(self, session_id: str, messages: Any, *, bearer_token: str) -> bool:
        self.seeded.append((session_id, list(messages)))
        return True

    async def title(self, client_words: str, reply: str, *, bearer_token: str) -> str | None:
        return self.title_text

    async def end_session(self, session_id: str, *, bearer_token: str) -> None:
        self.ended.append(session_id)


def _card(hold_id: str = "hold-1") -> dict[str, Any]:
    return {"hold_id": hold_id, "action": "create", "summary": QUESTION_SUMMARY}


VENUES_CARD = envelope(venue_list("venues-1", [{"name": "Cuts on King"}], {}, {}) or [])


def _confirm_card(hold_id: str = "hold-1") -> dict[str, Any]:
    return envelope(confirm_card(hold_id, "create"))


def _a_hold_turn(hold_id: str = "hold-1") -> list[tuple[EventType, dict[str, Any]]]:
    return [
        (EventType.TOKEN, {"text": REPLY}),
        (EventType.TOOL_ACTIVITY, {"tool": "search_providers", "node": "agent"}),
        (EventType.ACTION, VENUES_CARD),
        (EventType.ACTION, _confirm_card(hold_id)),
        (EventType.CONFIRM, _card(hold_id)),
        (EventType.HANGUP, {}),
        (EventType.DONE, {}),
    ]


class _Reporter:
    def __init__(self) -> None:
        self.reports: list[Any] = []

    async def report_ended(self, *args: Any, **kwargs: Any) -> None:
        self.reports.append((args, kwargs))

    async def aclose(self) -> None:
        return None

    def __getattr__(self, name: str) -> Any:
        async def _record(*args: Any, **kwargs: Any) -> None:
            self.reports.append((name, args, kwargs))

        return _record


async def _noop_lifespan(app: FastAPI) -> AsyncIterator[None]:
    yield


class _Service:
    def __init__(
        self,
        monkeypatch: pytest.MonkeyPatch,
        brain: _Brain,
        *,
        history: RecordingHistoryClient | None = None,
        be: _SquootBe | None = None,
        voice_enabled: bool = True,
        text_enabled: bool = True,
    ) -> None:
        monkeypatch.setenv("CONCIERGE_VOICE_ENABLED", "true" if voice_enabled else "false")
        monkeypatch.setenv("CONCIERGE_TEXT_CHANNEL_ENABLED", "true" if text_enabled else "false")
        monkeypatch.setenv("CONCIERGE_HISTORY_ENABLED", "true" if history is not None else "false")
        get_settings.cache_clear()
        self.brain = brain
        self.history = history
        self.be = be or _SquootBe({_jwt(): CALLER})
        self.reporter = _Reporter()
        self.app = create_app(
            lifespan_=_noop_lifespan,
            permission_verifier=permission_verifier_for_tests(),
            capacity_reporter=self.reporter,  # type: ignore[arg-type]
            history_client=history,
            bearer_validator=self.be.validator(),
        )
        self.app.state.brain_bridge = brain
        self.client = TestClient(self.app)

    def post(
        self, body: dict[str, Any], *, token: str | None = None, **headers: str
    ) -> httpx.Response:
        sent = {"Authorization": f"Bearer {token or _jwt()}", **headers}
        return self.client.post("/v1/concierge/messages", json=body, headers=sent)


def _events(response: httpx.Response) -> list[tuple[str, dict[str, Any]]]:
    assert response.status_code == 200, response.text
    assert response.headers["content-type"].startswith("text/event-stream")
    out: list[tuple[str, dict[str, Any]]] = []
    event = None
    for line in response.text.splitlines():
        if line.startswith("event:"):
            event = line.split(":", 1)[1].strip()
        elif line.startswith("data:") and event:
            out.append((event, json.loads(line.split(":", 1)[1].strip())))
            event = None
    return out


def _message(text: str = "A haircut near King Street tomorrow", **extra: Any) -> dict[str, Any]:
    return {"client_message_id": str(uuid.uuid4()), "conversation_id": None, "text": text, **extra}


# --- auth: the caller's bearer, never a voice lease -------------------------------------------


def test_a_message_without_a_bearer_is_401(monkeypatch: pytest.MonkeyPatch) -> None:
    service = _Service(monkeypatch, _Brain())
    response = service.client.post("/v1/concierge/messages", json=_message())
    assert response.status_code == 401
    assert response.json()["code"] == "unauthorized"
    assert service.brain.calls == [] and service.be.calls == 0


def test_a_bearer_squoot_be_refuses_is_401_and_no_brain_work_happens(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    service = _Service(monkeypatch, _Brain(_a_hold_turn()))
    response = service.post(_message(), token=_jwt("someone-else"))
    assert response.status_code == 401
    assert response.json() == {"code": "unauthorized", "detail": "unauthorized"}
    assert service.be.calls == 1
    assert service.brain.calls == []


def test_an_expired_bearer_is_401_without_asking_squoot_be(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    expired = _jwt(exp=time.time() - 60)
    service = _Service(monkeypatch, _Brain(), be=_SquootBe({expired: CALLER}))
    response = service.post(_message(), token=expired)
    assert response.status_code == 401
    assert service.be.calls == 0
    assert service.brain.calls == []


def test_a_valid_bearer_is_checked_once_and_takes_no_voice_lease(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    service = _Service(
        monkeypatch,
        _Brain(
            [(EventType.TOKEN, {"text": "Hi."}), (EventType.DONE, {})],
            [(EventType.TOKEN, {"text": "Hello again."}), (EventType.DONE, {})],
        ),
    )
    first = _events(service.post(_message("hello")))
    second = _events(service.post(_message("hello again")))
    assert first[-1][0] == "done" and second[-1][0] == "done"
    assert service.be.calls == 1, "the check is cached per token"
    # No voice permission, no lease, no session, no capacity report.
    assert service.app.state.voice_sessions.active_session_ids() == []
    assert service.reporter.reports == []
    # The brain is called with the caller's own bearer.
    assert {call["bearer_token"] for call in service.brain.calls} == {_jwt()}


async def test_a_token_naming_another_account_than_squoot_be_verified_is_refused() -> None:
    token = _jwt("u-claimed")
    validator = _SquootBe({token: "u-verified"}).validator()
    from concierge.textline.auth import TextUnauthorized

    with pytest.raises(TextUnauthorized):
        await validator.validate(token)


# --- the stream -------------------------------------------------------------------------------


def test_a_new_message_streams_accepted_text_cards_title_and_done(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    history = RecordingHistoryClient()
    service = _Service(monkeypatch, _Brain(_a_hold_turn()), history=history)
    body = _message()
    events = _events(service.post(body, **{"X-Timezone": "Australia/Brisbane"}))

    names = [name for name, _ in events]
    # The card is shown once, as the card: its summary is not repeated as reply text.
    assert names == ["accepted", "text", "activity", "action", "action", "title", "done"]
    accepted = events[0][1]
    conversation = accepted["conversation_id"]
    assert accepted == {
        "conversation_id": conversation,
        "client_message_id": body["client_message_id"],
        "new": True,
    }
    assert str(uuid.UUID(conversation)) == conversation
    assert events[1][1] == {"text": REPLY}
    # A2UI cards pass on verbatim (`concierge-agent-ui` FR-001).
    assert events[3][1] == VENUES_CARD
    assert events[4][1] == _confirm_card()
    assert all(QUESTION_SUMMARY not in data.get("text", "") for _, data in events)
    assert events[5][1] == {"conversation_id": conversation, "title": TITLE}
    reply_id = str(uuid.uuid5(NS_TEXT_REPLY, body["client_message_id"]))
    assert events[6][1] == {
        "conversation_id": conversation,
        "client_message_id": body["client_message_id"],
        "reply_message_id": reply_id,
    }

    # One brain turn on the conversation's thread, as typed text.
    [call] = service.brain.calls
    assert call["session_id"] == conversation
    assert call["modality"] == "text"
    assert call["message"] == body["text"] and call["a2ui_action"] is None
    assert call["turn_id"] == body["client_message_id"]
    assert call["caller_timezone"] == "Australia/Brisbane"

    # History: the client's words first (creating the conversation), then the reply, then the card
    # it asked right under it (FR-049), then a title.
    session = uuid.UUID(conversation).hex
    card_id = card_message_id(conversation, "hold-1")
    assert [(a.session_id, a.user_id, a.message_id, a.speaker) for a in history.attempts] == [
        (session, CALLER, body["client_message_id"], CLIENT),
        (session, CALLER, reply_id, CONCIERGE),
        (session, CALLER, card_id, CONCIERGE),
    ]
    assert history.messages() == [
        (conversation, CLIENT, body["text"]),
        (conversation, CONCIERGE, REPLY),
        (conversation, CONCIERGE, QUESTION_SUMMARY),
    ]
    assert history.cards() == [(conversation, "hold-1", QUESTION_SUMMARY)]
    reply, card = history.attempts[1], history.attempts[2]
    assert reply.hold_id is None
    # Each concierge message keeps the A2UI it was sent with, so a reopened chat redraws it (AUI-4):
    # the reply its VenueList, the card its ConfirmBooking. The client's own message none.
    assert history.attempts[0].a2ui is None
    assert reply.a2ui == VENUES_CARD["data"]["messages"]
    assert card.a2ui == _confirm_card()["data"]["messages"]
    assert card.spoken_at == reply.spoken_at, "stamped with the reply; squoot_be orders by arrival"
    assert history.titles == [(session, CALLER, conversation, TITLE)]


def test_a_re_ask_of_the_same_hold_records_no_second_card_and_a_tap_none(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """FR-049 over typing: the card of a hold goes into history once, under the reply that first
    asked it. The brain re-asking the same hold on a later turn, and the tap that books it, add
    replies but no card; a reopened chat redraws the one card, which squoot_be keeps with the
    hold's outcome."""
    history = RecordingHistoryClient()
    re_ask = [
        (EventType.TOKEN, {"text": "It's a 30 minute cut."}),
        (EventType.ACTION, _confirm_card()),
        (EventType.CONFIRM, {**_card(), "assistant_reply": "Still want it?"}),
        (EventType.DONE, {}),
    ]
    booked = [(EventType.TOKEN, {"text": BOOKED}), (EventType.DONE, {})]
    service = _Service(monkeypatch, _Brain(_a_hold_turn(), re_ask, booked), history=history)

    first = _events(service.post(_message()))
    conversation = first[0][1]["conversation_id"]
    asked_again = _events(service.post(_message("How long is it?", conversation_id=conversation)))
    assert asked_again[-1][0] == "done"
    # A re-ask keeps the brain's own explanation, and never the card's summary.
    assert [data["text"] for name, data in asked_again if name == "text"] == [
        "It's a 30 minute cut.",
        " Still want it?",
    ]
    tap = {
        "client_message_id": str(uuid.uuid4()),
        "conversation_id": conversation,
        "a2ui_action": book("hold-1"),
        "shown_hold_id": "hold-1",
    }
    assert _events(service.post(tap))[-1][0] == "done"

    assert history.cards() == [(conversation, "hold-1", QUESTION_SUMMARY)]
    assert [speaker for _, speaker, _ in history.messages()] == [
        CLIENT,
        CONCIERGE,
        CONCIERGE,  # the card, under the reply that first asked it
        CLIENT,
        CONCIERGE,
        CONCIERGE,  # the tap's reply
    ]
    assert history.messages()[-1] == (conversation, CONCIERGE, BOOKED)


def test_a_turn_whose_only_answer_is_the_card_records_the_card_and_no_empty_reply(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A brain that answers with the card alone: the stream shows the card and ends `done`, never
    `empty_reply`; history gets the card (FR-049) right under the client's message and no empty
    concierge message; a new conversation is still titled."""
    history = RecordingHistoryClient()
    only_the_card = [
        (EventType.ACTION, _confirm_card()),
        (EventType.CONFIRM, _card()),
        (EventType.DONE, {}),
    ]
    service = _Service(monkeypatch, _Brain(only_the_card), history=history)
    body = _message()
    events = _events(service.post(body))

    assert [name for name, _ in events] == ["accepted", "action", "title", "done"]
    conversation = events[0][1]["conversation_id"]
    assert history.messages() == [
        (conversation, CLIENT, body["text"]),
        (conversation, CONCIERGE, QUESTION_SUMMARY),
    ]
    assert history.cards() == [(conversation, "hold-1", QUESTION_SUMMARY)]
    assert all(a.text.strip() for a in history.attempts)
    assert [t[3] for t in history.titles] == [TITLE]


async def test_a_typed_card_and_the_voice_lines_card_of_the_same_hold_are_one_message() -> None:
    """D2 makes a hold reachable from both channels: both record its card under the same id."""
    backend = RecordingHistoryClient()
    conversation = str(uuid.uuid4())
    # The text channel recorded the hold's card first.
    await backend.record_detailed(
        session_id=uuid.UUID(conversation).hex,
        user_id=CALLER,
        conversation_id=conversation,
        message_id=card_message_id(conversation, "hold-1"),
        speaker=CONCIERGE,
        text=QUESTION_SUMMARY,
        spoken_at=datetime.now(UTC),
        hold_id="hold-1",
    )
    # The caller then talks on the line, on the same conversation, and the hold is re-asked.
    line = ConversationHistory(
        backend,
        session_id="lease",
        user_id=CALLER,
        start=ConversationStart.continuing(conversation),
    )
    line.user_turn("is that still on?")
    line.card_sent(_card())
    line.assistant_turn("It is. Book it?")
    await line.aclose()

    assert backend.cards() == [(conversation, "hold-1", QUESTION_SUMMARY)]
    assert len([a for a in backend.attempts if a.hold_id == "hold-1"]) == 2, "sent, stored once"


def test_the_stream_is_kept_alive_with_a_ping(monkeypatch: pytest.MonkeyPatch) -> None:
    service = _Service(
        monkeypatch, _Brain([(EventType.TOKEN, {"text": "Done."}), (EventType.DONE, {})], delay=1.3)
    )
    service.app.state.text_ping_seconds = 1
    response = service.post(_message())
    assert ": ping" in response.text
    assert _events(response)[-1][0] == "done"


def test_a_tap_resumes_the_named_hold_and_records_only_the_reply(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    history = RecordingHistoryClient()
    conversation = str(uuid.uuid4())
    service = _Service(
        monkeypatch,
        _Brain([(EventType.TOKEN, {"text": BOOKED}), (EventType.DONE, {})]),
        history=history,
    )
    body = {
        "client_message_id": str(uuid.uuid4()),
        "conversation_id": conversation,
        "a2ui_action": book("hold-1"),
        "a2ui_capabilities": CAPS,
        "shown_hold_id": "hold-1",
    }
    events = _events(service.post(body))

    assert [name for name, _ in events] == ["accepted", "text", "action", "done"]
    assert events[0][1]["new"] is False
    # The card on screen is no longer the armed gate's: it comes down (FR-014).
    assert card_kinds([events[2][1]]) == ["deleteSurface:confirm-hold-1"]
    [call] = service.brain.calls
    # The tap and the capabilities go to the brain as the app sent them (FR-004, FR-005).
    assert call["a2ui_action"] == book("hold-1")
    assert call["a2ui_capabilities"] == CAPS
    assert call["message"] is None and call["session_id"] == conversation
    assert [a.speaker for a in history.attempts] == [CONCIERGE]
    assert history.titles == []


def test_a_retried_message_gets_the_same_answer_and_runs_the_brain_once(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    history = RecordingHistoryClient()
    service = _Service(monkeypatch, _Brain(_a_hold_turn()), history=history)
    body = _message()
    first = _events(service.post(body))
    again = _events(service.post(body))
    assert again == first
    assert len(service.brain.calls) == 1
    assert len(history.stored) == 3, "the message, its reply and the card, once each"


def test_a_message_another_task_already_stored_is_a_duplicate(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    history = RecordingHistoryClient()
    body = _message(conversation_id=str(uuid.uuid4()))
    history.stored[body["client_message_id"]] = Attempt(
        "s",
        CALLER,
        body["conversation_id"],
        body["client_message_id"],
        CLIENT,
        "x",
        None,  # type: ignore[arg-type]
    )
    service = _Service(monkeypatch, _Brain(_a_hold_turn()), history=history)
    events = _events(service.post(body))
    assert [name for name, _ in events] == ["accepted", "error"]
    assert events[1][1]["code"] == "duplicate"
    assert service.brain.calls == []


def test_a_conversation_that_is_not_the_callers_is_404_and_runs_no_brain(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    conversation = str(uuid.uuid4())
    history = RecordingHistoryClient(not_found={conversation})
    service = _Service(monkeypatch, _Brain(_a_hold_turn()), history=history)
    response = service.post(_message(conversation_id=conversation))
    assert response.status_code == 404
    assert response.json()["code"] == "conversation_not_found"
    resumed = service.post(_message(conversation_id=str(uuid.uuid4()), resume=True))
    assert resumed.status_code == 404
    assert service.brain.calls == []


def test_resuming_a_kept_conversation_seeds_its_brain_thread_first(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    conversation = str(uuid.uuid4())
    earlier = [HistoryMessage(CLIENT, "A blow dry"), HistoryMessage(CONCIERGE, "Tomorrow at 9.")]
    history = RecordingHistoryClient(conversations={(conversation, _jwt()): earlier})
    service = _Service(
        monkeypatch,
        _Brain([(EventType.TOKEN, {"text": "Yes."}), (EventType.DONE, {})]),
        history=history,
    )
    events = _events(service.post(_message("Still on?", conversation_id=conversation, resume=True)))
    assert events[-1][0] == "done"
    assert service.brain.seeded == [(conversation, earlier)]
    assert history.reads == [(conversation, _jwt())]


@pytest.mark.parametrize(
    ("body", "status", "code"),
    [
        ({"client_message_id": "1", "text": "hi"}, 400, "bad_request"),
        ({"client_message_id": str(uuid.uuid4())}, 400, "bad_request"),
        (
            {
                "client_message_id": str(uuid.uuid4()),
                "conversation_id": str(uuid.uuid4()),
                "text": "hi",
                "a2ui_action": book("h"),
            },
            400,
            "bad_request",
        ),
        (
            {
                # An a2ui_action needs the conversation it answers.
                "client_message_id": str(uuid.uuid4()),
                "a2ui_action": book("h"),
            },
            400,
            "bad_request",
        ),
        (
            {
                # The old tap field (`concierge-agent-ui` FR-040).
                "client_message_id": str(uuid.uuid4()),
                "conversation_id": str(uuid.uuid4()),
                "confirm": {"hold_id": "h", "confirmed": True},
            },
            400,
            "bad_request",
        ),
        (
            {
                # A malformed action (FR-023).
                "client_message_id": str(uuid.uuid4()),
                "conversation_id": str(uuid.uuid4()),
                "a2ui_action": {"action": {"name": "x", "surfaceId": "s"}},
            },
            400,
            "bad_request",
        ),
        (
            {
                "client_message_id": str(uuid.uuid4()),
                "text": "hi",
                "a2ui_capabilities": ["squoot.concierge.v1"],
            },
            400,
            "bad_request",
        ),
        ({"client_message_id": str(uuid.uuid4()), "text": "   "}, 422, "empty"),
        ({"client_message_id": str(uuid.uuid4()), "text": "é" * 2001}, 422, "too_long"),
    ],
)
def test_a_malformed_message_is_refused_before_the_stream(
    monkeypatch: pytest.MonkeyPatch, body: dict[str, Any], status: int, code: str
) -> None:
    service = _Service(monkeypatch, _Brain())
    response = service.post(body)
    assert response.status_code == status
    assert response.json()["code"] == code
    assert service.brain.calls == []


def test_the_text_channel_switched_off_is_503(monkeypatch: pytest.MonkeyPatch) -> None:
    service = _Service(monkeypatch, _Brain(), text_enabled=False)
    response = service.post(_message())
    assert response.status_code == 503
    assert response.json()["code"] == "text_disabled"


def test_typing_is_answered_with_the_voice_kill_switch_on(monkeypatch: pytest.MonkeyPatch) -> None:
    """D4: voice off does not take typing down."""
    service = _Service(
        monkeypatch,
        _Brain([(EventType.TOKEN, {"text": "Hi."}), (EventType.DONE, {})]),
        voice_enabled=False,
    )
    assert service.client.get("/healthz").status_code == 200
    assert service.client.post("/webrtc/offer", json={}).status_code == 503
    assert _events(service.post(_message()))[-1][0] == "done"


@pytest.mark.parametrize(
    ("brain", "code"),
    [
        (_Brain(raises=BrainUnauthorized("s", status=401)), "unauthorized"),
        (_Brain(raises=BrainBusy("s")), "busy"),
        (_Brain(raises=StreamDropped("s")), "dropped"),
        (_Brain([(EventType.ERROR, {"message": "x"})]), "brain_error"),
        (_Brain([(EventType.DONE, {})]), "empty_reply"),
    ],
)
def test_a_brain_failure_ends_the_stream_with_its_code(
    monkeypatch: pytest.MonkeyPatch, brain: _Brain, code: str
) -> None:
    events = _events(_Service(monkeypatch, brain).post(_message()))
    assert [name for name, _ in events] == ["accepted", "error"]
    assert events[1][1]["code"] == code
    assert isinstance(events[1][1]["retryable"], bool)


# --- the turn outlives its response -------------------------------------------------------------


def _request(conversation: str | None = None, text: str = "hello") -> TextRequest:
    return TextRequest(str(uuid.uuid4()), conversation, False, text, None, None)


async def _turns_settle() -> None:
    from concierge.textline import channel as channel_module

    await asyncio.wait_for(asyncio.gather(*list(channel_module._TURN_TASKS)), 5.0)  # noqa: SLF001


async def test_a_client_that_leaves_early_still_gets_its_reply_recorded() -> None:
    history = RecordingHistoryClient()
    brain = _Brain([(EventType.TOKEN, {"text": REPLY}), (EventType.DONE, {})], delay=0.1)
    channel = TextChannel()
    request = _request()
    stream = await channel.open(
        request,
        user_id=CALLER,
        bearer_token=_jwt(),
        hints=TurnHints(),
        bridge=brain,
        history=history,
    )
    first = await anext(aiter(stream))
    assert first["event"] == "accepted"
    await stream.aclose()  # type: ignore[attr-defined]  # the app went away
    await _turns_settle()
    assert [a.speaker for a in history.attempts] == [CLIENT, CONCIERGE]
    # And a retry of the same message is answered from what the turn kept.
    replay = [
        e
        async for e in await channel.open(
            request,
            user_id=CALLER,
            bearer_token=_jwt(),
            hints=TurnHints(),
            bridge=brain,
            history=history,
        )
    ]
    assert [e["event"] for e in replay] == ["accepted", "text", "title", "done"]
    assert len(brain.calls) == 1


async def test_a_second_turn_on_a_busy_conversation_is_409() -> None:
    brain = _Brain(delay=0.2)
    channel = TextChannel()
    conversation = str(uuid.uuid4())
    await channel.open(
        _request(conversation),
        user_id=CALLER,
        bearer_token="t",
        hints=TurnHints(),
        bridge=brain,
        history=None,
    )
    with pytest.raises(TextChannelError) as refused:
        await channel.open(
            _request(conversation),
            user_id=CALLER,
            bearer_token="t",
            hints=TurnHints(),
            bridge=brain,
            history=None,
        )
    assert (refused.value.status, refused.value.code) == (409, "busy")
    await _turns_settle()


async def test_a_turn_with_no_answer_in_time_ends_with_timeout() -> None:
    channel = TextChannel(timeout_seconds=0.05)
    stream = await channel.open(
        _request(),
        user_id=CALLER,
        bearer_token="t",
        hints=TurnHints(),
        bridge=_Brain(delay=1.0),
        history=None,
    )
    events = [e async for e in stream]
    assert [e["event"] for e in events] == ["accepted", "error"]
    assert json.loads(events[1]["data"])["code"] == "timeout"


# --- one brain thread across channels, and the stale-tap guard, through the real brain ----------


async def test_a_gate_armed_by_voice_is_answered_by_a_text_tap_and_a_stale_tap_answers_nothing() -> (
    None
):
    """D2: the voice line and the text channel send the same conversation id as the brain session,
    so they share one thread. A hold the voice turn armed is resumed by a tap on the text channel;
    a tap naming any other hold answers nothing and takes its card down."""
    model = StreamingScriptedModel(
        replies=[AIMessage(content="", tool_calls=[_GATE_HOLD_CALL]), AIMessage(content=BOOKED)]
    )
    backend = StubBackend(now=_GATE_NOW)
    graph = build_graph(
        backend, checkpointer=InMemorySaver(), model_factory=lambda tier, tools: model
    )
    app = create_brain_app(graph=graph, backend=backend)
    client = httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://brain.test")
    bridge = BrainBridge("http://brain.test", client=client)
    bearer = _gate_jwt("u1")
    conversation = str(uuid.uuid4())
    try:
        # The voice line's delegated turn, on the line's conversation (its brain session id).
        hold_id = None
        async for event in bridge.iter_turn(
            conversation, bearer_token=bearer, message="book a haircut at three", modality="voice"
        ):
            if event.type is EventType.CONFIRM:
                hold_id = event.data["hold_id"]
        assert hold_id

        channel = TextChannel()

        async def _tap(hold: str) -> list[tuple[str, dict[str, Any]]]:
            request = TextRequest(
                str(uuid.uuid4()), conversation, False, None, book(hold), hold, CAPS
            )
            stream = await channel.open(
                request,
                user_id="u1",
                bearer_token=bearer,
                hints=TurnHints(),
                bridge=bridge,
                history=None,
            )
            return [(e["event"], json.loads(e["data"])) async for e in stream]

        stale = await _tap("some-other-hold")
        assert "deleteSurface:confirm-some-other-hold" in card_kinds(
            [data for name, data in stale if name == "action"]
        )
        assert len(await backend.my_bookings(Principal(user_id="u1"))) == 0, "nothing resumed"

        booked = await _tap(str(hold_id))
        assert booked[-1][0] == "done"
        assert any(name == "text" and BOOKED in data["text"] for name, data in booked)
        assert len(await backend.my_bookings(Principal(user_id="u1"))) == 1

        # The gate is gone: the same card tapped again answers nothing, and comes down.
        again = await _tap(str(hold_id))
        assert f"deleteSurface:confirm-{hold_id}" in card_kinds(
            [data for name, data in again if name == "action"]
        )
        assert len(await backend.my_bookings(Principal(user_id="u1"))) == 1
    finally:
        await client.aclose()
