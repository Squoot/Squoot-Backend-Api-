"""Interruptions mid-execution: a cut stream never cuts the brain (problems 5, 6, 8 and 17).

Every test here drives the REAL assembly over a real socket: ``create_app`` serving ``/v1/chat`` on
uvicorn, the real graph over a checkpointer, and the voice stage's own production clients — the
:class:`~concierge.transport.bridge.BrainBridge` and the ``ask_the_concierge`` / ``submit_gate_answer``
handlers. Only the model and the booking backend are stand-ins, and the backend's stand-in is the
stub with gates in it, so a test can hold a tool open while the caller presses, hangs up, or the
bridge times out. A real socket matters: a client that goes away is only seen by the server as
an ``http.disconnect``, which an in-process transport never delivers.

The model validates the Converse contract on every call (``assert_converse_valid``): a history
real Bedrock would refuse fails the turn here exactly where it fails on a call, as "the concierge
hit an error on this turn".

The problems, as found on the 2026-10-09 dev call and in its code reading:

- **P5.** A press (or any client that stops reading) cancelled ``/v1/chat``, and with it the graph
  node mid-tool. The model's tool call was saved with no answer, and every later turn on the
  thread was refused.
- **P6.** Two turns on one thread ran at once. Both could create holds; the last checkpoint write
  won and the other hold was orphaned.
- **P8.** A hold created as its turn was cut was never recorded, so never released. At hang-up
  nothing released an armed gate's hold, and the gate swallowed the thread's next message.
- **P17.** A resume cut after the commit landed left the gate armed; a later "no" released and
  recorded "declined, nothing booked" against a booking that exists.
"""

from __future__ import annotations

import asyncio
import base64
import contextlib
import json
import logging
import threading
import time
from collections.abc import AsyncIterator, Callable
from contextlib import asynccontextmanager
from datetime import UTC, datetime
from typing import Any

import pytest
import uvicorn
from langchain_core.messages import AIMessage, BaseMessage, HumanMessage, SystemMessage, ToolMessage
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.types import Command

from concierge.api import create_app
from concierge.brain.graph import build_graph
from concierge.memory import thread_id
from concierge.tools.backend import StubBackend
from concierge.tools.capabilities import idempotency_key
from concierge.tools.principal import PRINCIPAL_CONFIG_KEY, Principal
from concierge.transport.bridge import BrainBridge
from concierge.transport.delegation import _build_ask_the_concierge_handler
from concierge.transport.gate_answer import (
    DEFAULT_GATE_ANSWER_RECOVERY_MESSAGE,
    VerbatimTranscriptTracker,
    _build_gate_answer_handler,
)
from tests.unit._helpers import binding_for_tests
from tests.unit.test_converse_contract import assert_converse_valid

NOW = datetime(2026, 7, 17, 12, 0, tzinfo=UTC)
USER = "u1"
SESSION = "pc-voice-1"
TURN_ERROR = "the concierge hit an error on this turn"
CUT_LOG = "the run continues"
WAIT_LOG = "waits for this thread's previous run"
LEFT_WAITING_LOG = "it will not run"


def _hold_call(call_id: str, hour: int) -> dict[str, Any]:
    return {
        "name": "hold_create_booking",
        "args": {
            "business_id": "biz_salon_1",
            "service": "Men's Haircut",
            "staff_name": "Geoffrey",
            "start_at": NOW.replace(hour=hour).isoformat(),
            "location_id": "loc_bne_valley",
        },
        "id": call_id,
        "type": "tool_call",
    }


def _categories_call(call_id: str) -> dict[str, Any]:
    return {"name": "list_categories", "args": {}, "id": call_id, "type": "tool_call"}


# What the caller asks, mapped to the tool calls the model makes for it. Every id is unique within
# a thread, as a real model's are.
PLAN: dict[str, Callable[[int], list[dict[str, Any]]]] = {
    "what can I book": lambda n: [_categories_call(f"call_cat_{n}")],
    "book a haircut at three": lambda n: [_hold_call(f"call_hold_{n}", 15)],
    "actually make it four o'clock": lambda n: [_hold_call(f"call_hold_{n}", 16)],
}


class ConverseModel:
    """The brain's model, checking every history it is sent against the Converse contract.

    Replies by what the caller last said (``PLAN``): a planned request gets its tool calls, the gate's
    side question gets a short re-ask, anything else a plain sentence. Records every call so a test
    can count them, since LangGraph replays nodes and a count is what shows a replay.
    """

    def __init__(self) -> None:
        self.calls: list[list[BaseMessage]] = []
        self.gate = threading.Event()
        self.gate.set()
        self.thinking = 0
        self.most_thinking_at_once = 0

    async def ainvoke(self, messages: Any, config: Any = None, **kwargs: Any) -> AIMessage:
        body = [m for m in list(messages) if not isinstance(m, SystemMessage)]
        self.calls.append(body)
        assert_converse_valid(body, where=f"model call #{len(self.calls)}")
        self.thinking += 1
        self.most_thinking_at_once = max(self.most_thinking_at_once, self.thinking)
        try:
            while not self.gate.is_set():  # noqa: ASYNC110 - a cross-thread gate has no awaitable
                await asyncio.sleep(0.005)
        finally:
            self.thinking -= 1
        last = body[-1]
        if isinstance(last, HumanMessage) and str(last.content) in PLAN:
            return AIMessage(content="", tool_calls=PLAN[str(last.content)](len(self.calls)))
        if isinstance(last, ToolMessage) and "still on hold" in str(last.content):
            return AIMessage(content="Sorry, was that a yes?")
        return AIMessage(content=f"Reply number {len(self.calls)}.")


class GatedBackend(StubBackend):
    """The stub backend, with a gate in each step a caller can cut into.

    A gate is a ``threading.Event`` because the server runs on its own thread and loop. Waiting on
    one polls, so a cancelled task stops at once and says so in ``cancelled`` — that is how a test
    sees a node cut mid-tool. Each gate is open unless a test closes it.
    """

    def __init__(self) -> None:
        super().__init__(now=NOW)
        self.categories_gate = threading.Event()
        self.hold_gate = threading.Event()
        self.commit_gate = threading.Event()
        for gate in (self.categories_gate, self.hold_gate, self.commit_gate):
            gate.set()
        self.in_categories = threading.Event()
        self.in_hold = threading.Event()
        self.in_commit = threading.Event()
        self.cancelled: list[str] = []
        self.finished: list[str] = []
        self.created: list[str] = []
        self.commits: list[str] = []
        self.released: list[str] = []
        self._proposing = 0
        self.most_proposing_at_once = 0

    async def _wait(self, gate: threading.Event, step: str) -> None:
        try:
            while not gate.is_set():  # noqa: ASYNC110 - a cross-thread gate has no awaitable
                await asyncio.sleep(0.005)
        except asyncio.CancelledError:
            self.cancelled.append(step)
            raise
        self.finished.append(step)

    async def taxonomy(self, principal: Principal) -> Any:
        self.in_categories.set()
        await self._wait(self.categories_gate, "categories")
        return await super().taxonomy(principal)

    async def create_hold(self, principal: Principal, action: Any, **kwargs: Any) -> Any:
        self._proposing += 1
        self.most_proposing_at_once = max(self.most_proposing_at_once, self._proposing)
        try:
            # The hold exists from here: what is still on its way is the answer saying so.
            hold = await super().create_hold(principal, action, **kwargs)
            self.created.append(hold.hold_id)
            self.in_hold.set()
            await self._wait(self.hold_gate, "hold")
            return hold
        finally:
            self._proposing -= 1

    async def confirm_hold(self, principal: Principal, hold_id: str, idempotency_key: str) -> Any:
        # The booking exists from here: what is still on its way is the answer saying so.
        result = await super().confirm_hold(principal, hold_id, idempotency_key)
        self.commits.append(idempotency_key)
        self.in_commit.set()
        await self._wait(self.commit_gate, "commit")
        return result

    async def release_hold(self, principal: Principal, hold_id: str) -> None:
        self.released.append(hold_id)
        await super().release_hold(principal, hold_id)

    def live_holds(self) -> list[str]:
        return list(self._holds)


def _jwt(sub: str = USER) -> str:
    def b64(d: dict[str, Any]) -> str:
        return base64.urlsafe_b64encode(json.dumps(d).encode()).decode().rstrip("=")

    return f"{b64({'alg': 'none', 'typ': 'JWT'})}.{b64({'sub': sub})}.sig"


class _Call:
    """The slice of Pipecat's ``FunctionCallParams`` the two brain tools read."""

    def __init__(self, **arguments: str) -> None:
        self.arguments = arguments
        self.tool_call_id = "tc-1"
        self.llm = None
        self.results: list[str] = []

    async def result_callback(self, result: str, *, properties: Any = None) -> None:
        self.results.append(result)


class Brain:
    """One served concierge: the app on a real socket, its graph, backend and model."""

    def __init__(self) -> None:
        self.backend = GatedBackend()
        self.model = ConverseModel()
        self.graph = build_graph(
            self.backend, checkpointer=InMemorySaver(), model_factory=lambda t, tools: self.model
        )
        self.app = create_app(graph=self.graph, backend=self.backend)
        self.url = ""

    def config(self, session: str = SESSION, user: str = USER) -> dict[str, Any]:
        return {
            "configurable": {
                PRINCIPAL_CONFIG_KEY: Principal(user_id=user),
                "thread_id": thread_id(user, session),
            }
        }

    def state(self, session: str = SESSION, user: str = USER) -> Any:
        """The thread's checkpoint. Read only once the server is idle (``settled``)."""
        return self.graph.get_state(self.config(session, user))

    def tool_messages(self, session: str = SESSION) -> list[ToolMessage]:
        return [m for m in self.state(session).values["messages"] if isinstance(m, ToolMessage)]

    async def settled(self) -> None:
        """Wait until no run is left in flight on the server."""
        runs = getattr(self.app.state, "thread_runs", None)
        if runs is None:
            # Before the fix nothing outlives its request, so there is nothing to wait on.
            await asyncio.sleep(0.3)
            return
        await _until(lambda: runs.busy == 0)

    def ask(self, bridge: BrainBridge, session: str = SESSION) -> Any:
        """The realtime agent's ``ask_the_concierge`` handler, as the runner registers it."""
        return _build_ask_the_concierge_handler(
            bridge=bridge,
            session_id=session,
            credential=binding_for_tests(token=_jwt()),
            user_location=None,
            caller_timezone=None,
            timeout_seconds=45.0,
        )

    def answer(self, bridge: BrainBridge, said: str, session: str = SESSION) -> Any:
        """The realtime agent's ``submit_gate_answer`` handler, with the caller's words heard."""
        tracker = VerbatimTranscriptTracker()
        tracker.record(said)
        return _build_gate_answer_handler(
            bridge=bridge,
            session_id=session,
            credential=binding_for_tests(token=_jwt()),
            tracker=tracker,
            user_location=None,
        )


async def _until(predicate: Callable[[], bool], within: float = 5.0) -> None:
    async with asyncio.timeout(within):
        while not predicate():  # noqa: ASYNC110 - polling state another thread writes
            await asyncio.sleep(0.01)


@asynccontextmanager
async def _served(brain: Brain) -> AsyncIterator[Brain]:
    """Serve ``brain.app`` on a loopback port, on its own thread and loop, as uvicorn runs it.

    Its own thread, not this test's loop: uvicorn installs signal handlers on the main thread, and
    sse-starlette reads those to decide the server is shutting down — process-wide, for every SSE
    test after this one.
    """
    server = uvicorn.Server(
        uvicorn.Config(
            brain.app,
            host="127.0.0.1",
            port=0,
            lifespan="off",
            log_level="critical",
            timeout_graceful_shutdown=1,
        )
    )
    thread = threading.Thread(target=server.run, daemon=True)
    thread.start()
    try:
        await _until(lambda: server.started)
        brain.url = f"http://127.0.0.1:{server.servers[0].sockets[0].getsockname()[1]}"
        yield brain
    finally:
        for gate in (
            brain.backend.categories_gate,
            brain.backend.hold_gate,
            brain.backend.commit_gate,
            brain.model.gate,
        ):
            gate.set()
        server.should_exit = True
        await asyncio.to_thread(thread.join, 5)


@asynccontextmanager
async def _bridge(brain: Brain, **kwargs: Any) -> AsyncIterator[BrainBridge]:
    bridge = BrainBridge(brain.url, **kwargs)
    try:
        yield bridge
    finally:
        await bridge.aclose()


def _logged(caplog: pytest.LogCaptureFixture, text: str) -> bool:
    return any(text in record.getMessage() for record in list(caplog.records))


async def _cut(task: asyncio.Task[Any]) -> None:
    """Cancel a running brain tool the way Pipecat does: a press, a cancel, or a hang-up."""
    task.cancel()
    with contextlib.suppress(asyncio.CancelledError):
        await task


async def _seen_cut(brain: Brain, caplog: pytest.LogCaptureFixture, step: str) -> None:
    """Give the server a moment to see its client go.

    With the fix the run logs that it carries on without its client, and every test that cuts
    asserts that line — so none can pass on a cut that never reached the server. Before the fix
    nothing says so: the request's stream is cancelled, and the node it was running is left
    behind, finishing its tool with no loop to save the result."""
    with contextlib.suppress(TimeoutError):
        await _until(
            lambda: step in brain.backend.cancelled or _logged(caplog, CUT_LOG), within=1.0
        )


@pytest.fixture(autouse=True)
def _log_turns(caplog: pytest.LogCaptureFixture) -> None:
    caplog.set_level(logging.INFO, logger="concierge")


# --------------------------------------------------------------------------------------
# P5: a press during a search cuts the stream, never the tool.
# --------------------------------------------------------------------------------------


async def test_p5_a_press_mid_search_never_cuts_the_tool_or_breaks_the_thread(
    caplog: pytest.LogCaptureFixture,
) -> None:
    async with _served(Brain()) as brain, _bridge(brain) as bridge:
        brain.backend.categories_gate.clear()
        first = _Call(request="what can I book")
        running = asyncio.create_task(brain.ask(bridge)(first))
        await _until(brain.backend.in_categories.is_set)

        await _cut(running)
        await _seen_cut(brain, caplog, "categories")
        brain.backend.categories_gate.set()
        await brain.settled()

        second = _Call(request="and what about nails")
        await brain.ask(bridge)(second)
        await brain.settled()

        assert second.results and TURN_ERROR not in second.results[0], second.results
        # The read ran once, to the end, and its answer was saved.
        assert brain.backend.cancelled == []
        assert brain.backend.finished == ["categories"]
        assert first.results == [], "a cancelled delegation must never speak"
        # Three model calls: the search, the answer to it, and the next turn. Every one of them
        # was checked against the Converse contract, the next turn's included.
        assert len(brain.model.calls) == 3
        assert _logged(caplog, CUT_LOG)


async def test_p5_a_dangling_tool_call_is_answered_before_the_model_sees_it() -> None:
    """Belt and braces for a thread already broken (a process that died mid-tool, or a thread cut
    before this fix): the next model call is still one Bedrock accepts."""
    backend = GatedBackend()
    model = ConverseModel()
    graph = build_graph(backend, checkpointer=InMemorySaver(), model_factory=lambda t, tools: model)
    config = {"configurable": {PRINCIPAL_CONFIG_KEY: Principal(user_id=USER), "thread_id": "t"}}

    backend.categories_gate.clear()
    cut = asyncio.create_task(
        graph.ainvoke({"messages": [HumanMessage("what can I book")]}, config)
    )
    await _until(backend.in_categories.is_set)
    await _cut(cut)
    backend.categories_gate.set()
    assert backend.cancelled == ["categories"]  # the injection: gate really was cut mid-tool

    result = await graph.ainvoke({"messages": [HumanMessage("and what about nails")]}, config)

    assert len(model.calls) == 2
    assert result["messages"][-1].content == "Reply number 2."
    # Repaired for the model only: the checkpoint keeps what really happened.
    saved = result["messages"]
    assert not any(isinstance(m, ToolMessage) for m in saved)


# --------------------------------------------------------------------------------------
# P6: one thread, one run at a time.
# --------------------------------------------------------------------------------------


@pytest.mark.parametrize("first_run_is", ["thinking", "proposing"])
async def test_p6_a_second_turn_waits_for_the_first_and_no_hold_is_orphaned(
    first_run_is: str, caplog: pytest.LogCaptureFixture
) -> None:
    """ "Actually, four" said while the first request is still running: a second delegation on the
    same thread, as the realtime agent makes one (it never cancels the first).

    ``thinking``: the first run is still in its model call, so both runs start from the same
    checkpoint — both propose, the last write wins and one hold is orphaned. ``proposing``: the
    first has saved its hold call and is waiting on the backend, so the second run's model call
    meets a tool call nothing has answered yet."""
    async with _served(Brain()) as brain, _bridge(brain) as bridge:
        gate, entered = (
            (brain.model.gate, lambda: brain.model.thinking == 1)
            if first_run_is == "thinking"
            else (brain.backend.hold_gate, brain.backend.in_hold.is_set)
        )
        gate.clear()
        first = _Call(request="book a haircut at three")
        second = _Call(request="actually make it four o'clock")
        running_first = asyncio.create_task(brain.ask(bridge)(first))
        await _until(entered)

        running_second = asyncio.create_task(brain.ask(bridge)(second))
        with contextlib.suppress(TimeoutError):
            await _until(
                lambda: (
                    brain.model.thinking == 2 or bool(second.results) or _logged(caplog, WAIT_LOG)
                ),
                within=1.0,
            )
        gate.set()
        await asyncio.gather(running_first, running_second)
        await brain.settled()

        assert TURN_ERROR not in " ".join(first.results + second.results), second.results
        armed = brain.state().values.get("pending_confirmation")
        live = brain.backend.live_holds()
        orphans = [h for h in live if not armed or h != armed["hold_id"]]
        assert orphans == [], f"orphaned holds: {orphans}"
        # The second turn met the gate the first one armed and changed its course: the three
        # o'clock hold was released, then the four o'clock one proposed, one after the other.
        first_hold, second_hold = brain.backend.created
        assert brain.backend.released == [first_hold]
        assert armed is not None and armed["hold_id"] == second_hold
        assert brain.backend.most_proposing_at_once == 1
        assert brain.model.most_thinking_at_once == 1
        assert _logged(caplog, WAIT_LOG)


# --------------------------------------------------------------------------------------
# P8: a hold created as its turn is cut is recorded; hang-up releases it and disarms the gate.
# --------------------------------------------------------------------------------------


async def test_p8_a_hold_created_as_the_turn_is_cut_is_still_recorded(
    caplog: pytest.LogCaptureFixture,
) -> None:
    async with _served(Brain()) as brain, _bridge(brain) as bridge:
        brain.backend.hold_gate.clear()
        running = asyncio.create_task(brain.ask(bridge)(_Call(request="book a haircut at three")))
        await _until(brain.backend.in_hold.is_set)

        await _cut(running)
        await _seen_cut(brain, caplog, "hold")
        brain.backend.hold_gate.set()
        await brain.settled()

        (created,) = brain.backend.created
        # Recorded, so it could be released: its client was gone before the gate was asked, so
        # nobody would ever answer it (audit 2026-10-14, ``test_audit_brain_gate``).
        assert any(m.tool_call_id.startswith("call_hold_") for m in brain.tool_messages()), (
            f"hold {created} was created but never recorded"
        )
        assert brain.backend.released == [created], (
            f"hold {created} left behind; live holds: {brain.backend.live_holds()}"
        )
        assert not brain.state().interrupts
        assert _logged(caplog, CUT_LOG)


async def test_p8_hang_up_releases_the_open_hold_and_disarms_the_gate(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Through the voice runner itself: a call whose last delegation armed a gate ends, and the
    runner tells the brain with the session's own bearer."""
    import concierge.transport.runner as runner_module
    from concierge.transport.permission import VoicePermissionArtifact
    from concierge.transport.session import VoiceSessionRegistry

    async with _served(Brain()) as brain, _bridge(brain) as bridge:
        stages: dict[str, Any] = {}

        async def _stages(**kwargs: Any) -> object:
            stages.update(kwargs)
            return object()

        class _Task:
            async def cancel(self) -> None:
                return None

            async def queue_frame(self, *_a: Any, **_k: Any) -> None:
                return None

        class _Runner:
            def __init__(self, **_kwargs: Any) -> None:
                pass

            async def run(self, _task: Any) -> None:
                # The call: one delegation that ends at the gate. Then the caller hangs up.
                ask = _build_ask_the_concierge_handler(
                    bridge=stages["bridge"],
                    session_id=stages["session_id"],
                    credential=stages["credential"],
                    user_location=None,
                    caller_timezone=None,
                    timeout_seconds=45.0,
                )
                await ask(_Call(request="book a haircut at three"))

        class _Connection:
            pc_id = SESSION

            def __init__(self) -> None:
                self.handlers: dict[str, Any] = {}

            def event_handler(self, name: str) -> Any:
                def register(fn: Any) -> Any:
                    self.handlers[name] = fn
                    return fn

                return register

            async def disconnect(self) -> None:
                return None

        monkeypatch.setattr("concierge.transport.pipeline.realtime_stages", _stages)
        monkeypatch.setattr("concierge.transport.pipeline.build_pipeline", lambda s: object())
        monkeypatch.setattr("pipecat.pipeline.task.PipelineTask", lambda *a, **k: _Task())
        monkeypatch.setattr("pipecat.pipeline.runner.PipelineRunner", _Runner)

        await runner_module._run_voice_session(
            _Connection(),
            VoicePermissionArtifact(
                subject=USER, access_token=_jwt(), expires_at=time.monotonic() + 600
            ),
            VoiceSessionRegistry(voice_enabled=True, max_session_seconds=600.0, clock=lambda: 0.0),
            bridge,
            object(),
        )
        await brain.settled()

        (created,) = brain.backend.created
        assert brain.backend.live_holds() == [], "hang-up left the hold blocking the slot"
        assert brain.backend.released == [created]
        state = brain.state()
        assert not state.interrupts, "hang-up left the gate armed"
        # confirm answered the held call itself, once, and said why; no model call was spent on a
        # caller who is gone.
        answers = [m for m in brain.tool_messages() if m.tool_call_id == "call_hold_1"]
        assert len(answers) == 1 and "ended" in str(answers[0].content)
        assert len(brain.model.calls) == 1

        # The thread's next message is a turn of its own, never an answer to the dead gate.
        after = _Call(request="yes")
        await brain.ask(bridge)(after)
        await brain.settled()
        assert brain.backend.commits == []
        assert after.results and TURN_ERROR not in after.results[0]


async def test_ending_a_session_reaches_only_the_callers_own_thread() -> None:
    """Identity comes from the bearer, never the body: another user naming this session ends
    nothing here, and no bearer at all is refused."""
    import httpx

    async with _served(Brain()) as brain, _bridge(brain) as bridge:
        await brain.ask(bridge)(_Call(request="book a haircut at three"))
        await brain.settled()

        async with httpx.AsyncClient(base_url=brain.url) as client:
            anonymous = await client.post("/v1/session/end", json={"session_id": SESSION})
            assert anonymous.status_code == 401
        await bridge.end_session(SESSION, bearer_token=_jwt("someone-else"))
        await brain.settled()

        assert brain.backend.released == []
        assert brain.state().interrupts, "another user's session end disarmed this gate"


# --------------------------------------------------------------------------------------
# P17: a resume cut after its commit landed records the booking, never "declined".
# --------------------------------------------------------------------------------------


@pytest.mark.parametrize("cut_by", ["read_timeout", "hang_up"])
async def test_p17_a_commit_cut_short_is_recorded_and_a_later_no_never_unbooks_it(
    cut_by: str, caplog: pytest.LogCaptureFixture
) -> None:
    async with _served(Brain()) as brain, _bridge(brain) as bridge:
        proposal = _Call(request="book a haircut at three")
        await brain.ask(bridge)(proposal)
        await brain.settled()
        assert brain.state().interrupts, "precondition: the gate is armed"

        brain.backend.commit_gate.clear()
        yes = _Call(answer="yes")
        if cut_by == "read_timeout":
            # The bridge gives up on a silent stream; the voice stage speaks its recovery line.
            async with _bridge(brain, read_timeout=0.5) as impatient:
                await brain.answer(impatient, "yes")(yes)
            assert yes.results == [DEFAULT_GATE_ANSWER_RECOVERY_MESSAGE]
        else:
            running = asyncio.create_task(brain.answer(bridge, "yes")(yes))
            await _until(brain.backend.in_commit.is_set)
            await _cut(running)
        await _seen_cut(brain, caplog, "commit")
        brain.backend.commit_gate.set()
        await brain.settled()

        await brain.answer(bridge, "no")(_Call(answer="no"))
        await brain.settled()

        outcomes = [str(m.content) for m in brain.tool_messages()]
        assert not any("declined" in text or "Nothing was booked" in text for text in outcomes), (
            outcomes
        )
        assert brain.backend.released == [], "a 'no' released a hold whose booking exists"
        assert any(m.name == "confirm_hold" for m in brain.tool_messages())
        # One commit, under the key the thread and hold have always derived.
        (key,) = brain.backend.commits
        assert key == idempotency_key(thread_id(USER, SESSION), brain.backend.created[0])
        assert _logged(caplog, CUT_LOG)


# --------------------------------------------------------------------------------------
# A gate the client never received is released, not answered.
# --------------------------------------------------------------------------------------


async def test_a_gate_whose_question_never_reached_the_caller_is_released_not_answered(
    caplog: pytest.LogCaptureFixture,
) -> None:
    """A run that outlives its client can end at a gate nobody heard. The caller's next answer
    would otherwise resolve it: "yes, book it" reads as consent to whatever was held, and the
    caller never heard what that was. Re-stating it instead met their next request with a question
    about one they had moved on from (audit 2026-10-14), so the run that armed it releases it."""
    async with _served(Brain()) as brain, _bridge(brain) as bridge:
        brain.backend.hold_gate.clear()
        running = asyncio.create_task(brain.ask(bridge)(_Call(request="book a haircut at three")))
        await _until(brain.backend.in_hold.is_set)
        await _cut(running)
        await _seen_cut(brain, caplog, "hold")
        brain.backend.hold_gate.set()
        await brain.settled()
        (created,) = brain.backend.created
        assert brain.backend.released == [created], "the unheard proposal kept its hold"
        assert not brain.state().interrupts

        # The caller's own words: the agent's never answer a gate at all.
        next_turn = _Call(answer="yes, book it")
        await brain.answer(bridge, "yes, book it")(next_turn)
        await brain.settled()

        assert brain.backend.commits == []
        (spoken,) = next_turn.results
        assert "Geoffrey" not in spoken, f"the unheard gate was re-stated: {spoken!r}"
        assert _logged(caplog, CUT_LOG)


async def test_positive_control_the_same_words_commit_a_gate_the_caller_did_hear() -> None:
    """Proves the test above is not vacuous: the words it sends do commit a heard gate."""
    async with _served(Brain()) as brain, _bridge(brain) as bridge:
        await brain.ask(bridge)(_Call(request="book a haircut at three"))
        await brain.settled()
        await brain.answer(bridge, "yes, book it")(_Call(answer="yes, book it"))
        await brain.settled()
        assert len(brain.backend.commits) == 1


# --------------------------------------------------------------------------------------
# The wait is bounded, and a shutdown lets runs finish before the checkpointer closes.
# --------------------------------------------------------------------------------------


async def test_a_turn_that_waits_too_long_for_the_previous_one_says_so(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import concierge.api.turns as turns

    monkeypatch.setattr(turns, "TURN_WAIT_SECONDS", 0.3)
    async with _served(Brain()) as brain, _bridge(brain) as bridge:
        brain.backend.categories_gate.clear()
        first = asyncio.create_task(brain.ask(bridge)(_Call(request="what can I book")))
        await _until(brain.backend.in_categories.is_set)

        waited = _Call(request="and what about nails")
        await brain.ask(bridge)(waited)
        (spoken,) = waited.results
        assert "still finishing" in spoken
        assert len(brain.model.calls) == 1, "the turn that gave up must not run"

        brain.backend.categories_gate.set()
        await first
        await brain.settled()


def test_a_turn_gives_up_waiting_before_the_voice_stage_gives_up_on_it() -> None:
    """The two limits must not cross. A turn that waited out the voice stage's own limit would run
    after the agent had already spoken its recovery line: a run nobody hears, free to propose a
    hold. Giving up first, the turn says so in an ``error`` the agent can still speak."""
    import inspect

    from concierge.api.turns import TURN_WAIT_SECONDS
    from concierge.transport.delegation import DEFAULT_DELEGATION_TIMEOUT_SECONDS

    read_timeout = inspect.signature(BrainBridge).parameters["read_timeout"].default
    assert TURN_WAIT_SECONDS < DEFAULT_DELEGATION_TIMEOUT_SECONDS
    assert TURN_WAIT_SECONDS < read_timeout


async def test_a_turn_whose_caller_left_while_it_waited_never_starts(
    caplog: pytest.LogCaptureFixture,
) -> None:
    """The caller asks to book while a search is still running, then presses and moves on before
    the search ends. Their booking turn was still waiting for the thread: started now, it would
    propose a hold nobody hears about. It never starts — no hold, and its words reach neither the
    model nor the checkpoint. A turn that HAS started still runs to the end (P5)."""
    async with _served(Brain()) as brain, _bridge(brain) as bridge:
        brain.backend.categories_gate.clear()
        first = _Call(request="what can I book")
        running_first = asyncio.create_task(brain.ask(bridge)(first))
        await _until(brain.backend.in_categories.is_set)

        second = _Call(request="book a haircut at three")
        waiting = asyncio.create_task(brain.ask(bridge)(second))
        await _until(lambda: _logged(caplog, WAIT_LOG))
        await _cut(waiting)
        # The injection: the server saw this client go while its turn was still waiting.
        await _until(lambda: _logged(caplog, "client left"))
        brain.backend.categories_gate.set()
        await running_first
        await brain.settled()

        assert first.results and TURN_ERROR not in first.results[0], first.results
        assert second.results == [], "a cancelled delegation must never speak"
        assert brain.backend.created == [], f"an unheard turn proposed: {brain.backend.created}"
        said = [str(m.content) for m in brain.state().values["messages"]]
        assert "book a haircut at three" not in said
        # The search and the answer to it; nothing for the dropped turn.
        assert len(brain.model.calls) == 2
        assert brain.state().interrupts == ()
        assert _logged(caplog, LEFT_WAITING_LOG)


async def test_shutdown_lets_a_run_its_client_left_finish_before_the_checkpointer_closes(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    """Served with ``api.lifespan``, as on ECS: a deploy stops the server, uvicorn cuts every open
    response once its grace runs out, and the runs behind them must still reach their checkpoint
    before the checkpointer closes."""
    import concierge.api as api
    from concierge.config import get_settings
    from concierge.memory import checkpointer as real_checkpointer

    get_settings.cache_clear()
    backend = GatedBackend()
    model = ConverseModel()
    finished_at_close: list[list[str]] = []

    @asynccontextmanager
    async def _checkpointer() -> AsyncIterator[Any]:
        async with real_checkpointer() as saver:
            yield saver
            finished_at_close.append(list(backend.finished))

    monkeypatch.setattr(api, "checkpointer", _checkpointer)
    monkeypatch.setattr(api, "_build_backend", lambda: backend)
    monkeypatch.setattr("concierge.brain.model.build_model", lambda tier, tools: model)
    app = api.create_app()
    server = uvicorn.Server(
        uvicorn.Config(
            app, host="127.0.0.1", port=0, log_level="critical", timeout_graceful_shutdown=0.5
        )
    )
    thread = threading.Thread(target=server.run, daemon=True)
    thread.start()
    try:
        await _until(lambda: server.started)
        url = f"http://127.0.0.1:{server.servers[0].sockets[0].getsockname()[1]}"
        backend.categories_gate.clear()
        async with BrainBridge(url) as bridge:
            ask = _build_ask_the_concierge_handler(
                bridge=bridge,
                session_id=SESSION,
                credential=binding_for_tests(token=_jwt()),
                user_location=None,
                caller_timezone=None,
                timeout_seconds=45.0,
            )
            call = _Call(request="what can I book")
            running = asyncio.create_task(ask(call))
            await _until(backend.in_categories.is_set)

            server.should_exit = True  # the deploy's SIGTERM
            await _until(lambda: _logged(caplog, CUT_LOG) or bool(backend.cancelled))
            backend.categories_gate.set()
            await running
            await asyncio.to_thread(thread.join, 10)
    finally:
        backend.categories_gate.set()
        server.should_exit = True
        await asyncio.to_thread(thread.join, 10)
        get_settings.cache_clear()

    assert backend.cancelled == [], "shutdown cut the run mid-tool"
    assert finished_at_close == [["categories"]], "the checkpointer closed under a running turn"


def test_session_end_resume_never_reaches_the_model() -> None:
    """The graph half of a hang-up, alone: ``confirm`` answers the held call and the run stops
    before ``agent`` — the caller is gone, so nothing is generated for them."""
    backend = GatedBackend()
    model = ConverseModel()
    graph = build_graph(backend, checkpointer=InMemorySaver(), model_factory=lambda t, tools: model)
    config = {"configurable": {PRINCIPAL_CONFIG_KEY: Principal(user_id=USER), "thread_id": "t"}}

    async def _run() -> None:
        from concierge.brain.graph import SESSION_ENDED

        await graph.ainvoke({"messages": [HumanMessage("book a haircut at three")]}, config)
        calls = len(model.calls)
        await graph.ainvoke(Command(resume=SESSION_ENDED), config, interrupt_before=["agent"])
        assert len(model.calls) == calls

    asyncio.run(_run())
    state = graph.get_state(config)
    assert not state.interrupts
    assert backend.released == backend.created
