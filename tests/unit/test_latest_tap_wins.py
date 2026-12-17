"""Queued taps on one card: the latest tap wins (#278).

A dev call on 2026-12-01 got nine taps on one service menu card in eleven seconds. Each queued on
the thread behind the turn before it, each ran, and the caller heard (and history kept) nine
replies in a row. Now, of the taps on one card still waiting for the thread, only the newest runs;
the older ones end at once with no reply and no history row, and one fact line each. A tap on
another card, and a spoken or typed turn, is never dropped.

Every test drives the real ``/v1/chat`` app over the real graph and stub backend, with requests
truly concurrent (``httpx`` over ASGI) so the taps really queue on the thread's lock.
"""

from __future__ import annotations

import asyncio
import json
import logging
from collections.abc import AsyncIterator
from typing import Any

import httpx
import pytest
from langchain_core.callbacks import AsyncCallbackManagerForLLMRun
from langchain_core.messages import AIMessage, BaseMessage, HumanMessage
from langchain_core.outputs import ChatGenerationChunk
from langgraph.checkpoint.memory import InMemorySaver

from concierge.api import _tap_card, create_app
from concierge.api.events import ChatRequest
from concierge.brain.graph import build_graph
from concierge.config import get_settings
from concierge.conversation_history import CONCIERGE
from concierge.tools.backend import StubBackend
from tests.unit._a2ui import CAPS, book, ordinary
from tests.unit.test_api import NOW, _jwt
from tests.unit.test_conversation_log_agents import StreamingScriptedModel
from tests.unit.test_voice_history import CONVERSATION, USER, FakeHistory

VOICE = {"Authorization": f"Bearer {_jwt(USER)}", "X-Modality": "voice"}
MENU = "services-0beb004cfbbf46f9"
OTHER = "slots-1a2b3c4d5e6f7a8b"


class GatedModel(StreamingScriptedModel):
    """Answers every call with a numbered line, the first one only once ``gate`` is set: the
    spoken turn holds the thread while the taps queue behind it. Keeps what each call was told."""

    gate: Any = None
    told: list[str] = []

    async def _astream(  # type: ignore[override]
        self,
        messages: list[BaseMessage],
        stop: list[str] | None = None,
        run_manager: AsyncCallbackManagerForLLMRun | None = None,
        **kwargs: Any,
    ) -> AsyncIterator[ChatGenerationChunk]:
        last = next(m for m in reversed(messages) if isinstance(m, HumanMessage))
        self.told.append(str(last.content))
        if len(self.told) == 1 and self.gate is not None:
            await self.gate.wait()
        self.replies = [AIMessage(content=f"Reply {len(self.told)}.")]
        async for chunk in super()._astream(messages, stop, run_manager, **kwargs):
            yield chunk


def _tap(surface: str, service: str) -> dict[str, Any]:
    return {
        "version": "1.0",
        "action": {
            "name": "pick_service",
            "surfaceId": surface,
            "sourceComponentId": "choice_0",
            "timestamp": "2026-12-01T12:03:31Z",
            "context": {"service": service, "business_id": "h_f4f239316da7912796f8c718"},
        },
    }


def _parse(body: str) -> list[tuple[str, dict]]:
    out: list[tuple[str, dict]] = []
    event = None
    for line in body.splitlines():
        if line.startswith("event:"):
            event = line.split(":", 1)[1].strip()
        elif line.startswith("data:") and event:
            out.append((event, json.loads(line.split(":", 1)[1].strip())))
            event = None
    return out


def _spoken(events: list[tuple[str, dict]]) -> str:
    """The reply's words, without the call's one greeting (``Hi, ``) on its first turn."""
    return "".join(d["text"] for e, d in events if e == "token").removeprefix("Hi, ")


@pytest.fixture
def history_on(monkeypatch: pytest.MonkeyPatch) -> Any:
    monkeypatch.setenv("CONCIERGE_HISTORY_ENABLED", "true")
    monkeypatch.setenv("CONCIERGE_VOICE_SERVICE_SECRET", "service-secret-for-tests")
    # The wait line is not what these tests are about: off, so a queued turn says nothing of it.
    monkeypatch.setenv("CONCIERGE_VOICE_WAIT_LINE_AFTER_SECONDS", "0")
    monkeypatch.setenv("CONCIERGE_VOICE_CHECK_IN_AFTER_SECONDS", "0")
    get_settings.cache_clear()
    yield
    get_settings.cache_clear()


class _Call:
    """The real app, one model held on its first call, and a fake history client."""

    def __init__(self) -> None:
        self.gate = asyncio.Event()
        self.model = GatedModel(replies=[], gate=self.gate, told=[])
        self.history = FakeHistory()
        backend = StubBackend(now=NOW)
        graph = build_graph(
            backend, checkpointer=InMemorySaver(), model_factory=lambda tier, tools: self.model
        )

        async def titler(words: str, reply: str) -> str | None:
            return None

        self.app = create_app(
            graph=graph, backend=backend, titler=titler, history_client=self.history
        )
        self.client = httpx.AsyncClient(
            transport=httpx.ASGITransport(app=self.app), base_url="http://brain"
        )
        self.sent: list[asyncio.Task[list[tuple[str, dict]]]] = []
        # One item per turn whose run has reached the thread's lock (queued behind it, or holding
        # it): `send` waits on this instead of polling, so a turn that runs and ends at once (the
        # lone tap) cannot slip between two looks.
        self.reached: asyncio.Queue[None] = asyncio.Queue()
        runs = self.app.state.thread_runs
        drive = runs._drive

        async def reaching(*args: Any, **kwargs: Any) -> None:
            # Nothing awaits between this put and the lock's acquire inside `drive`, so by the
            # time `send` wakes, this run is in the lock's FIFO queue or holds the lock.
            self.reached.put_nowait(None)
            await drive(*args, **kwargs)

        runs._drive = reaching

    async def _post(self, body: dict[str, Any]) -> list[tuple[str, dict]]:
        payload = {"session_id": CONVERSATION, "a2ui_capabilities": CAPS, **body}
        response = await self.client.post("/v1/chat", headers=VOICE, json=payload)
        assert response.status_code == 200
        return _parse(response.text)

    async def send(self, body: dict[str, Any]) -> asyncio.Task[list[tuple[str, dict]]]:
        """Send one turn and wait until it is in the thread's queue (or running)."""
        task = asyncio.ensure_future(self._post(body))
        self.sent.append(task)
        try:
            await asyncio.wait_for(self.reached.get(), 10)
        except TimeoutError:
            raise AssertionError("the turn never reached the thread") from None
        return task

    async def finish(self) -> list[list[tuple[str, dict]]]:
        self.gate.set()
        results = await asyncio.wait_for(asyncio.gather(*self.sent), 20)
        await self.app.state.voice_history.drain()
        await self.client.aclose()
        return list(results)


def _superseded_lines(caplog: pytest.LogCaptureFixture) -> list[str]:
    return [r.getMessage() for r in caplog.records if "event=tap_superseded" in r.getMessage()]


async def test_three_queued_taps_on_one_card_get_one_reply_and_one_row(
    history_on: None, caplog: pytest.LogCaptureFixture
) -> None:
    caplog.set_level(logging.INFO)
    call = _Call()
    await call.send({"message": "I need a haircut tomorrow around midday"})
    for service in ("Buzz Cut", "Kids Cut", "Head Shave"):
        await call.send({"a2ui_action": _tap(MENU, service)})
    spoken, *taps = await call.finish()

    assert _spoken(spoken) == "Reply 1."
    # Only the newest tap ran: one model call for it, and only its stream carries words.
    assert len(call.model.told) == 2, call.model.told
    assert "Head Shave" in call.model.told[1]
    assert [_spoken(t) for t in taps] == ["", "", "Reply 2."]
    # A dropped tap ends cleanly: a `done` and nothing else, so the gateway says nothing for it.
    for dropped in taps[:2]:
        assert [e for e, _ in dropped] == ["done"]
    # History: the spoken turn's two rows and ONE reply row for the taps.
    replies = call.history.stored(CONCIERGE)
    assert [r["text"].removeprefix("Hi, ") for r in replies] == ["Reply 1.", "Reply 2."]
    assert len(call.history.rows) == 3
    # One fact line per dropped tap, naming no service.
    lines = _superseded_lines(caplog)
    assert len(lines) == 2, lines
    assert not any("Buzz" in line or "Kids" in line for line in lines)
    ended = [r.getMessage() for r in caplog.records if "event=turn_end" in r.getMessage()]
    assert sum("outcome=superseded" in line for line in ended) == 2


async def test_a_tap_on_another_card_is_never_dropped(
    history_on: None, caplog: pytest.LogCaptureFixture
) -> None:
    caplog.set_level(logging.INFO)
    call = _Call()
    await call.send({"message": "I need a haircut tomorrow"})
    await call.send({"a2ui_action": _tap(MENU, "Buzz Cut")})
    await call.send({"a2ui_action": _tap(OTHER, "Kids Cut")})
    _, first, second = await call.finish()

    assert _spoken(first) == "Reply 2."
    assert _spoken(second) == "Reply 3."
    assert len(call.model.told) == 3
    assert len(call.history.stored(CONCIERGE)) == 3
    assert _superseded_lines(caplog) == []


async def test_a_spoken_turn_queued_among_taps_is_never_dropped(
    history_on: None, caplog: pytest.LogCaptureFixture
) -> None:
    caplog.set_level(logging.INFO)
    call = _Call()
    await call.send({"message": "I need a haircut tomorrow"})
    await call.send({"a2ui_action": _tap(MENU, "Buzz Cut")})
    await call.send({"message": "actually anything after lunch"})
    await call.send({"message": "or the day after"})
    await call.send({"a2ui_action": _tap(MENU, "Head Shave")})
    _, tap_one, words_one, words_two, tap_two = await call.finish()

    assert _spoken(tap_one) == ""
    assert _spoken(words_one) == "Reply 2."
    assert _spoken(words_two) == "Reply 3."
    assert _spoken(tap_two) == "Reply 4."
    assert len(call.model.told) == 4
    assert len(_superseded_lines(caplog)) == 1


async def test_a_lone_tap_runs_as_before(history_on: None) -> None:
    call = _Call()
    call.gate.set()
    await call.send({"a2ui_action": _tap(MENU, "Buzz Cut")})
    (tap,) = await call.finish()
    assert _spoken(tap) == "Reply 1."
    assert len(call.history.stored(CONCIERGE)) == 1


def test_only_a_tap_on_an_ordinary_card_can_be_replaced() -> None:
    """A gate answer (Book or Cancel on a confirm card), words, and a malformed action are never
    keyed, so a later tap never drops them."""
    assert _tap_card(ChatRequest(session_id="s", a2ui_action=_tap(MENU, "Buzz Cut"))) == MENU
    assert _tap_card(ChatRequest(session_id="s", a2ui_action=ordinary())) == "slots-abc"
    assert _tap_card(ChatRequest(session_id="s", a2ui_action=book("hold-1"))) is None
    assert _tap_card(ChatRequest(session_id="s", message="a haircut")) is None
    assert _tap_card(ChatRequest(session_id="s", a2ui_action={"nonsense": True})) is None
