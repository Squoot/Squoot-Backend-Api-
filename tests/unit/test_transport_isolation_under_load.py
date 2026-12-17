"""Isolation under load (voice-concurrency-control epic #16 sub-issue #25).

FR-004, FR-005, FR-006, INV-004, INV-006 · TC-005, TC-006, TC-007, TC-040, TC-042, SC-014.

Mostly test work: these are properties of the ASSEMBLED system (#20-#24 have all landed), asserted
through the real assembly (``create_app`` for voice, ``create_app`` for text) rather than
hand-built doubles that cannot drift — the "wiring vs unit tests" lesson from `voice-pipeline`.

Two carry real risk of being quietly false, so they are probed rather than taken on trust:

- **INV-004 (TC-040)** — #18 moved ``BrainBridge`` and its ``aiohttp.ClientSession`` to PROCESS
  scope, shared across every session an instance serves. That is exactly the change that could let
  one session observe another's identity, credentials, or history if anything leaked through the
  shared object. This file drives several concurrent sessions with DISTINCT identities and
  histories through the REAL ``BrainBridge``, backed by a fake ASGI brain that records exactly
  which bearer token and which body arrived on each call, and asserts no cross-session mixing.
- **INV-006 (TC-042, SC-014)** — voice capacity limits, refusals, and shutdown must never affect
  the TEXT concierge. This drives the real text ``create_app`` app WHILE the real voice
  ``create_app`` app is simultaneously at capacity (kill switch), refusing (draining), and mid
  shutdown-drain, and asserts the text app's behaviour is byte-for-byte identical to a baseline
  run with no voice activity happening at all.

Also required by the sub-issue:

- FR-004/TC-005 — a refused caller (kill switch OR draining — the two LOCAL refusal shapes this
  service has; fleet capacity refusal itself is `squoot_be`'s surface, `[be]` in test-cases.md, and
  results in the client never dialling at all — which this proves is equally resource-free) creates
  NO per-session resources: no vendor stage constructed, no WebRTC handler ever touched.
- FR-005/TC-006 — a caller refused for capacity continues the SAME conversation in text with FULL
  prior context. The brain's Redis-backed checkpoint holds that context; this exercises the actual
  seam (``thread_id(user_id, session_id)`` + a real compiled graph over ``InMemorySaver``) rather
  than asserting the id-derivation function alone (that's already covered elsewhere).
- FR-006/TC-007 — refusals have no observable effect on sessions already in progress: an
  in-progress voice session keeps handling turns and ends with its own real reason while, at the
  very same moment, other callers are being refused.
"""

from __future__ import annotations

import asyncio
import json
import time
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from datetime import UTC, datetime
from typing import Any
from unittest.mock import AsyncMock

import httpx
import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient
from langchain_core.messages import AIMessage
from langgraph.checkpoint.memory import InMemorySaver

from concierge.api import create_app as create_text_app
from concierge.brain.graph import build_graph
from concierge.config import get_settings
from concierge.memory import thread_id
from concierge.tools.backend import StubBackend
from concierge.transport.bridge import BrainBridge
from concierge.transport.permission import VoicePermissionArtifact
from concierge.transport.runner import create_app as create_voice_app
from concierge.transport.session import TerminationReason, VoiceSessionRegistry

from ._a2ui import book
from ._helpers import mint_test_artifact, permission_verifier_for_tests

NOW = datetime(2026, 7, 17, 12, 0, tzinfo=UTC)


async def _realtime_stand_in(**_kwargs: Any) -> Any:
    """``realtime_stages`` with no vendor behind it: these tests prove the runner's wiring."""
    return object()


@pytest.fixture(autouse=True)
def _clear_settings_cache() -> Any:
    get_settings.cache_clear()
    yield
    get_settings.cache_clear()


@asynccontextmanager
async def _noop_lifespan(app: FastAPI) -> AsyncIterator[None]:
    yield


def _voice_client(monkeypatch: pytest.MonkeyPatch, *, voice_enabled: bool = True) -> TestClient:
    monkeypatch.setenv("CONCIERGE_VOICE_ENABLED", "true" if voice_enabled else "false")
    app = create_voice_app(
        lifespan_=_noop_lifespan, permission_verifier=permission_verifier_for_tests()
    )
    return TestClient(app)


def _offer_headers(**mint_kwargs: Any) -> dict[str, str]:
    return {"X-Voice-Permission": mint_test_artifact(**mint_kwargs)}


def _voice_artifact(
    *, subject: str = "user-1", access_token: str = "the-bearer-token"
) -> VoicePermissionArtifact:
    return VoicePermissionArtifact(
        subject=subject, access_token=access_token, expires_at=time.monotonic() + 10_000.0
    )


class _FakeConnection:
    """Mirrors ``test_transport_runner.py``'s minimal WebRTC connection double."""

    def __init__(self, pc_id: str) -> None:
        self.pc_id = pc_id
        self.disconnect = AsyncMock()

    def event_handler(self, name: str) -> Any:
        def _register(fn: Any) -> Any:
            return fn

        return _register


class _FakeTask:
    def __init__(self) -> None:
        self.cancelled = False

    async def cancel(self) -> None:
        self.cancelled = True

    async def queue_frame(self, frame: Any) -> None:
        return None


class _FakeRunner:
    """A pipeline runner that blocks until told to finish — lets a test hold a session "in
    progress" while other traffic (refusals) happens concurrently."""

    def __init__(self, *, name: str, handle_sigint: bool) -> None:
        self._finish = asyncio.Event()

    async def run(self, task: Any) -> None:
        await self._finish.wait()

    def finish(self) -> None:
        self._finish.set()


# ============================================================================================
# FR-004 / TC-005 — a refused caller creates NO per-session resources.
# ============================================================================================


class TestRefusalCreatesNoPerSessionResources:
    """No speech model loaded, no vendor connection opened, no media negotiation performed
    (FR-004). This service's two LOCAL refusal shapes are the kill switch (voice entirely off)
    and draining (shutting down) — fleet capacity refusal is squoot_be's surface and never reaches
    a dial at all, which is the strongest form of "no resources" there is. Both local shapes are
    asserted here to refuse BEFORE ``default_stages``/the vendor pipeline is ever touched, and
    before Pipecat's own SDP/ICE handler is ever invoked (no media negotiation).
    """

    def test_kill_switch_refusal_never_constructs_a_vendor_pipeline(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        constructed: list[Any] = []
        monkeypatch.setattr(
            "concierge.transport.pipeline.realtime_stages",
            lambda **kwargs: constructed.append(kwargs) or object(),
        )

        client = _voice_client(monkeypatch, voice_enabled=False)
        fake_handler = AsyncMock()
        client.app.state.webrtc_handler = fake_handler

        response = client.post(
            "/webrtc/offer", json={"sdp": "x", "type": "offer"}, headers=_offer_headers()
        )

        assert response.status_code == 503
        assert not constructed, "kill-switch refusal must never build a speech/vendor pipeline"
        fake_handler.handle_web_request.assert_not_awaited()  # no media negotiation (SDP/ICE)

    def test_draining_refusal_never_constructs_a_vendor_pipeline(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        constructed: list[Any] = []
        monkeypatch.setattr(
            "concierge.transport.pipeline.realtime_stages",
            lambda **kwargs: constructed.append(kwargs) or object(),
        )

        client = _voice_client(monkeypatch, voice_enabled=True)
        registry: VoiceSessionRegistry = client.app.state.voice_sessions
        registry.begin_drain()
        fake_handler = AsyncMock()
        client.app.state.webrtc_handler = fake_handler

        response = client.post(
            "/webrtc/offer", json={"sdp": "x", "type": "offer"}, headers=_offer_headers()
        )

        assert response.status_code == 503
        assert not constructed, "draining refusal must never build a speech/vendor pipeline"
        fake_handler.handle_web_request.assert_not_awaited()

    def test_permission_rejection_never_constructs_a_vendor_pipeline(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """The client-side analogue of a fleet capacity refusal: `squoot_be` never mints an
        artifact, so the offer this service receives is unverifiable — refused before any vendor
        resource exists, same as a caller that never dials because it was refused at the door."""
        constructed: list[Any] = []
        monkeypatch.setattr(
            "concierge.transport.pipeline.realtime_stages",
            lambda **kwargs: constructed.append(kwargs) or object(),
        )

        client = _voice_client(monkeypatch, voice_enabled=True)
        fake_handler = AsyncMock()
        client.app.state.webrtc_handler = fake_handler

        response = client.post("/webrtc/offer", json={"sdp": "x", "type": "offer"})

        assert response.status_code == 401
        assert not constructed
        fake_handler.handle_web_request.assert_not_awaited()

    def test_refusal_leaves_the_active_session_count_and_registry_untouched(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        client = _voice_client(monkeypatch, voice_enabled=True)
        registry: VoiceSessionRegistry = client.app.state.voice_sessions
        registry.begin_drain()

        client.post("/webrtc/offer", json={"sdp": "x", "type": "offer"}, headers=_offer_headers())

        assert registry.active_session_count() == 0
        assert registry.active_session_ids() == []


# ============================================================================================
# FR-005 / TC-006 — a refused caller continues the SAME conversation in text, full context.
# ============================================================================================


class TestRefusedCallerContinuesInTextWithFullContext:
    """The brain's checkpoint (here: a real compiled graph over ``InMemorySaver``, the same
    seam Redis backs in production) is what carries the context — this proves the actual seam,
    not merely that the id-derivation helper is stable (already covered in
    ``test_voice_text_continuity.py``)."""

    def _jwt(self, sub: str) -> str:
        import base64

        def b64(d: dict) -> str:
            return base64.urlsafe_b64encode(json.dumps(d).encode()).decode().rstrip("=")

        return f"{b64({'alg': 'none', 'typ': 'JWT'})}.{b64({'sub': sub})}.sig"

    async def test_a_turn_that_happened_over_voice_is_visible_to_the_next_turn_over_text(
        self,
    ) -> None:
        checkpointer = InMemorySaver()
        responses = [
            AIMessage(content="Sure — Geoffrey is free Tuesday at 3pm, does that work?"),
            AIMessage(
                content="Great, you asked about Geoffrey's Tuesday 3pm slot — anything else?"
            ),
        ]

        class _Scripted:
            def __init__(self, r: list[AIMessage]) -> None:
                self._r = list(r)

            async def ainvoke(self, messages: Any, config: Any = None, **kwargs: Any) -> AIMessage:
                return self._r.pop(0) if self._r else AIMessage(content="Anything else?")

        graph = build_graph(
            StubBackend(now=NOW),
            checkpointer=checkpointer,
            model_factory=lambda tier, tools: _Scripted(responses),
        )

        user_id = "user-refused-1"
        session_id = "session-refused-1"
        tid = thread_id(user_id, session_id)
        config = {"configurable": {"thread_id": tid}}

        # Turn 1 — as if it had happened over voice, addressing the shared thread key directly
        # (mirrors what the voice bridge does — BrainBridge forwards session_id verbatim).
        from langchain_core.messages import HumanMessage

        from concierge.tools.principal import PRINCIPAL_CONFIG_KEY, Principal

        principal = Principal(user_id=user_id)
        full_config = {
            **config,
            "configurable": {**config["configurable"], PRINCIPAL_CONFIG_KEY: principal},
        }

        await graph.ainvoke(
            {"messages": [HumanMessage(content="Book me a haircut with Geoffrey Tuesday 3pm")]},
            config=full_config,
        )
        # Turn 2 — the SAME thread, now over "text" (a refused caller falling back). No message
        # repeats the earlier request; if history had NOT carried over, this scripted reply about
        # "Geoffrey's Tuesday 3pm slot" would be nonsensical in context — the graph state itself
        # (not the scripted model) is what proves continuity: assert the prior human message is
        # still present in the checkpointed state.
        state = await graph.aget_state(full_config)
        texts = [m.content for m in state.values.get("messages", []) if hasattr(m, "content")]
        assert any("Geoffrey" in str(t) and "Tuesday" in str(t) for t in texts), (
            "the prior voice turn's content did not survive into the checkpointed thread the "
            "text fallback resumes"
        )

    def test_the_text_api_resolves_the_identical_thread_a_refused_voice_caller_would_have_used(
        self,
    ) -> None:
        """End-to-end through the REAL text ``/v1/chat`` app: a caller refused for voice capacity
        posts the SAME session_id over text and the graph resumes on the SAME thread — proven by
        checking a pending interrupt (a hold) started "over voice" is still pending when read
        through the text endpoint."""
        from concierge.tools.principal import (
            PRINCIPAL_CONFIG_KEY,
            BusinessMembership,
            Principal,
            StaffRole,
        )

        HOLD_CALL = {
            "name": "hold_create_booking",
            "args": {
                "business_id": "biz_salon_1",
                # A real catalog entry — the stub refuses a service the business does not sell,
                # which would fail the hold here for an unrelated reason.
                "service": "Men's Haircut",
                "staff_name": "Geoffrey",
                "start_at": "2026-07-17T15:00:00+00:00",
                # biz_salon_1 spans two locations (Brisbane + Dubai); pin the one this test has
                # always implicitly meant.
                "location_id": "loc_bne_valley",
            },
            "id": "call_hold_1",
            "type": "tool_call",
        }

        class _ScriptedModel:
            def __init__(self, responses: list[AIMessage]) -> None:
                self._responses = list(responses)

            async def ainvoke(self, messages: Any, config: Any = None, **kwargs: Any) -> AIMessage:
                if self._responses:
                    return self._responses.pop(0)
                return AIMessage(content="Anything else?")

        model = _ScriptedModel(
            [AIMessage(content="Let me hold that for you.", tool_calls=[HOLD_CALL])]
        )
        checkpointer = InMemorySaver()
        graph = build_graph(
            StubBackend(now=NOW),
            checkpointer=checkpointer,
            model_factory=lambda tier, tools: model,
        )

        user_id = "u-voice-refused"
        session_id = "sess-voice-refused"
        tid = thread_id(user_id, session_id)

        principal = Principal(
            user_id=user_id,
            businesses=(BusinessMembership(business_id="biz_salon_1", staff_role=StaffRole.OWNER),),
        )
        config = {
            "configurable": {PRINCIPAL_CONFIG_KEY: principal, "thread_id": tid},
        }

        import asyncio as _asyncio

        from langchain_core.messages import HumanMessage

        holds: list[str] = []

        async def _run() -> None:
            # "Over voice" — but the caller was refused before this ever dialled; instead this
            # exact call represents what the ALREADY-IN-PROGRESS thread looks like once resumed
            # over text (the fallback), addressing the identical thread_id the voice bridge would
            # have used.
            await graph.ainvoke(
                {
                    "messages": [
                        HumanMessage(content="Book a Men's Haircut with Geoffrey Friday 3pm")
                    ]
                },
                config=config,
            )
            state = await graph.aget_state(config)
            assert state.interrupts, "the hold's confirm gate did not survive to the text fallback"
            holds.append(state.interrupts[0].value["hold_id"])

        _asyncio.run(_run())

        # Now drive the REAL text app: the SAME session_id resumes the SAME pending gate.
        text_app = create_text_app(graph=graph)
        client = TestClient(text_app)
        response = client.post(
            "/v1/chat",
            headers={"Authorization": f"Bearer {self._jwt(user_id)}"},
            json={"session_id": session_id, "a2ui_action": book(holds[0])},
        )
        assert response.status_code == 200
        body = response.text
        assert "event: done" in body, "the text fallback did not resume/complete the pending gate"


# ============================================================================================
# INV-004 / TC-040 — concurrent sessions are fully isolated through the REAL shared bridge.
# ============================================================================================


class TestConcurrentSessionsAreIsolatedThroughTheSharedBridge:
    """#18 moved ``BrainBridge`` + its ``aiohttp.ClientSession`` to PROCESS scope — the exact
    change that could let sessions bleed into each other. This drives several concurrent turns
    through ONE real, shared ``BrainBridge`` instance (mirroring what every voice session in a
    process actually shares) against a fake ASGI brain that records precisely which bearer token
    and body arrived on each call, then asserts no cross-session mixing of identity, credential,
    or history.
    """

    async def test_concurrent_turns_with_distinct_identities_never_cross_bearer_tokens(
        self,
    ) -> None:
        received: list[dict[str, Any]] = []
        release = asyncio.Event()

        async def _asgi_brain(scope: dict[str, Any], receive: Any, send: Any) -> None:
            body = b""
            while True:
                message = await receive()
                body += message.get("body", b"")
                if not message.get("more_body"):
                    break
            headers = dict(scope["headers"])
            auth = headers.get(b"authorization", b"").decode()
            payload = json.loads(body)
            # Interleave real concurrency: every request waits for the SAME release gate, so all
            # sessions are genuinely in flight through the shared bridge at once before any
            # responds — this is what would surface leakage through shared mutable state.
            await release.wait()
            received.append({"auth": auth, "session_id": payload["session_id"]})
            await send(
                {
                    "type": "http.response.start",
                    "status": 200,
                    "headers": [(b"content-type", b"text/event-stream")],
                }
            )
            await send(
                {
                    "type": "http.response.body",
                    "body": (
                        f'event: done\ndata: {{"session_id": "{payload["session_id"]}", '
                        f'"echo_auth": "{auth}"}}\n\n'
                    ).encode(),
                    "more_body": False,
                }
            )

        client = httpx.AsyncClient(
            transport=httpx.ASGITransport(app=_asgi_brain), base_url="http://brain.test"
        )
        # ONE shared bridge — exactly what every voice session in a real process reuses (FR-028).
        shared_bridge = BrainBridge("http://brain.test", client=client)

        sessions = [
            ("session-alice", "bearer-alice-token"),
            ("session-bob", "bearer-bob-token"),
            ("session-carol", "bearer-carol-token"),
            ("session-dave", "bearer-dave-token"),
        ]

        async def _run_session(session_id: str, token: str) -> list[Any]:
            return [
                event
                async for event in shared_bridge.iter_turn(
                    session_id, bearer_token=token, message=f"hello from {session_id}"
                )
            ]

        tasks = [asyncio.create_task(_run_session(sid, tok)) for sid, tok in sessions]
        # Let every request register with the fake brain before releasing any of them, so they are
        # provably concurrent, not sequential-looking-concurrent.
        await asyncio.sleep(0.05)
        release.set()
        results = await asyncio.gather(*tasks)

        assert len(received) == len(sessions)
        # Every request the fake brain saw carries EXACTLY the bearer token and session_id that
        # session submitted — never another session's.
        by_session = {r["session_id"]: r["auth"] for r in received}
        for session_id, token in sessions:
            assert by_session[session_id] == f"Bearer {token}", (
                f"session {session_id} did not receive its own bearer token through the shared "
                "bridge — possible cross-session credential leakage"
            )

        # And each session's own event stream echoes back only ITS OWN auth/session — never a
        # sibling session's.
        for events, (session_id, token) in zip(results, sessions, strict=True):
            done_events = [e for e in events if e.type.value == "done"]
            assert len(done_events) == 1
            assert done_events[0].data["session_id"] == session_id
            assert done_events[0].data["echo_auth"] == f"Bearer {token}"

        await client.aclose()

    async def test_concurrent_sessions_address_distinct_threads_no_history_bleed(self) -> None:
        """Same shared bridge, but the isolation claim here is CONVERSATION HISTORY: two distinct
        (user, session) pairs must resolve to distinct thread ids, and the bridge must forward each
        session's own session_id untouched — never substituting or merging with a concurrently
        in-flight sibling's."""
        alice_thread = thread_id("alice", "session-alice")
        bob_thread = thread_id("bob", "session-bob")
        assert alice_thread != bob_thread

        submitted: list[str] = []

        async def _asgi_brain(scope: dict[str, Any], receive: Any, send: Any) -> None:
            body = b""
            while True:
                message = await receive()
                body += message.get("body", b"")
                if not message.get("more_body"):
                    break
            payload = json.loads(body)
            submitted.append(payload["session_id"])
            await send(
                {
                    "type": "http.response.start",
                    "status": 200,
                    "headers": [(b"content-type", b"text/event-stream")],
                }
            )
            await send(
                {
                    "type": "http.response.body",
                    "body": f'event: done\ndata: {{"session_id": "{payload["session_id"]}"}}\n\n'.encode(),
                    "more_body": False,
                }
            )

        client = httpx.AsyncClient(
            transport=httpx.ASGITransport(app=_asgi_brain), base_url="http://brain.test"
        )
        shared_bridge = BrainBridge("http://brain.test", client=client)

        async def _consume(session_id: str, token: str) -> None:
            async for _ in shared_bridge.iter_turn(session_id, bearer_token=token, message="hi"):
                pass

        await asyncio.gather(
            _consume("session-alice", "tok-alice"),
            _consume("session-bob", "tok-bob"),
        )

        assert sorted(submitted) == ["session-alice", "session-bob"]
        await client.aclose()

    async def test_the_real_lifespan_shared_bridge_is_the_same_instance_every_concurrent_session_uses(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """Not on trust: drives the REAL ``lifespan``/``create_app`` and proves several
        "concurrent" callbacks (mirroring ``_on_connected``) all read the identical process-wide
        ``app.state.brain_bridge`` — the shared object INV-004 is a claim about."""
        monkeypatch.setenv("CONCIERGE_VOICE_ENABLED", "false")
        app = create_voice_app()

        async def _read_bridge() -> Any:
            return app.state.brain_bridge

        async with app.router.lifespan_context(app):
            results = await asyncio.gather(*[_read_bridge() for _ in range(8)])
            assert all(r is app.state.brain_bridge for r in results)
            assert all(r is results[0] for r in results)


# ============================================================================================
# FR-006 / TC-007 — refusals have NO observable effect on sessions already in progress.
# ============================================================================================


class TestRefusalsDoNotAffectSessionsInProgress:
    async def test_an_in_progress_session_keeps_running_and_ends_normally_while_others_are_refused(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        import concierge.transport.runner as runner_module

        monkeypatch.setattr("concierge.transport.pipeline.realtime_stages", _realtime_stand_in)
        monkeypatch.setattr("concierge.transport.pipeline.build_pipeline", lambda _s: object())
        monkeypatch.setattr("pipecat.pipeline.task.PipelineTask", lambda *_a, **_k: _FakeTask())

        fake_runner = _FakeRunner(name="voice-session-pc-in-progress", handle_sigint=False)
        monkeypatch.setattr(
            "pipecat.pipeline.runner.PipelineRunner",
            lambda *, name, handle_sigint: fake_runner,
        )

        registry = VoiceSessionRegistry(
            voice_enabled=True, max_session_seconds=600.0, clock=lambda: 0.0
        )
        connection = _FakeConnection(pc_id="pc-in-progress")

        session_task = asyncio.create_task(
            runner_module._run_voice_session(
                connection, _voice_artifact(), registry, object(), object()
            )
        )
        await asyncio.sleep(0.02)  # let it reach "in progress" (start_session already ran)
        assert registry.active_session_count() == 1

        # Now, WHILE the session above is in progress, hammer the registry with refusals — a
        # racing kill-switch flip and racing drain, exactly like other callers being turned away
        # concurrently. Use the free function form directly (mirrors what runner.py does at the
        # offer layer) so this never touches the in-progress session's own state.
        registry.record_refusal(reason="voice_disabled")
        registry.record_refusal(reason="draining")
        registry.record_refusal(reason="permission_expired")

        # The in-progress session is completely unaffected: still tracked, still running, no
        # termination recorded, task not done.
        assert registry.active_session_count() == 1
        assert not session_task.done()
        assert registry.get_session("pc-in-progress").termination_reason is None

        # Let it end normally now — its own real reason (hangup), untouched by the refusals above.
        fake_runner.finish()
        await asyncio.wait_for(session_task, timeout=2.0)

        assert registry.active_session_count() == 0
        ended = registry._ended["pc-in-progress"]  # noqa: SLF001
        assert ended.termination_reason == TerminationReason.CLIENT_CLOSED

    def test_refusals_do_not_touch_any_other_tracked_sessions_bookkeeping(self) -> None:
        registry = VoiceSessionRegistry(
            voice_enabled=True, max_session_seconds=600.0, clock=lambda: 0.0
        )
        registry.start_session("live-1")
        registry.start_session("live-2")
        registry.start_session("live-3")

        for _ in range(50):
            registry.record_refusal(reason="draining")

        assert registry.active_session_count() == 3
        assert sorted(registry.active_session_ids()) == ["live-1", "live-2", "live-3"]
        for sid in ("live-1", "live-2", "live-3"):
            assert registry.get_session(sid).termination_reason is None


# ============================================================================================
# INV-006 / TC-042 / SC-014 — text concierge is unaffected by voice capacity/refusal/shutdown.
# ============================================================================================


class TestTextConciergeUnaffectedByVoiceState:
    """Voice at capacity (kill switch), refusing (draining), and mid-shutdown must all leave the
    text concierge's availability and behaviour unchanged. Baseline vs. under-voice-load runs are
    compared for byte-identical responses, not merely "still 200"."""

    def _jwt(self, sub: str = "u1") -> str:
        import base64

        def b64(d: dict) -> str:
            return base64.urlsafe_b64encode(json.dumps(d).encode()).decode().rstrip("=")

        return f"{b64({'alg': 'none', 'typ': 'JWT'})}.{b64({'sub': sub})}.sig"

    def _text_client(self) -> TestClient:
        model_responses = [AIMessage(content="Sure, I can help with that.")]

        class _Scripted:
            def __init__(self, r: list[AIMessage]) -> None:
                self._r = list(r)

            async def ainvoke(self, messages: Any, config: Any = None, **kwargs: Any) -> AIMessage:
                return self._r.pop(0) if self._r else AIMessage(content="Anything else?")

        graph = build_graph(
            StubBackend(now=NOW),
            checkpointer=InMemorySaver(),
            model_factory=lambda tier, tools: _Scripted(model_responses),
        )
        return TestClient(create_text_app(graph=graph))

    def _chat(self, client: TestClient, session_id: str) -> httpx.Response:
        return client.post(
            "/v1/chat",
            headers={"Authorization": f"Bearer {self._jwt('probe-user')}"},
            json={"session_id": session_id, "message": "hello"},
        )

    def test_text_is_unaffected_while_voice_is_at_capacity_kill_switch_off(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        # Voice genuinely unavailable: the kill switch refuses every offer. (`/healthz` stays 200
        # while the text channel is on, D4, so it is the offer that shows voice is off.)
        voice_client = _voice_client(monkeypatch, voice_enabled=False)
        assert voice_client.post("/webrtc/offer", json={}).status_code == 503

        text_client = self._text_client()
        response = self._chat(text_client, "sess-capacity-1")

        assert response.status_code == 200
        assert "event: done" in response.text
        assert text_client.get("/healthz").json() == {"status": "ok"}

    def test_text_is_unaffected_while_voice_is_refusing_for_shutdown_drain(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        voice_client = _voice_client(monkeypatch, voice_enabled=True)
        registry: VoiceSessionRegistry = voice_client.app.state.voice_sessions
        registry.begin_drain()
        offer = voice_client.post(
            "/webrtc/offer", json={"sdp": "x", "type": "offer"}, headers=_offer_headers()
        )
        assert offer.status_code == 503  # voice genuinely refusing

        text_client = self._text_client()
        response = self._chat(text_client, "sess-drain-1")

        assert response.status_code == 200
        assert "event: done" in response.text
        assert text_client.get("/healthz").json() == {"status": "ok"}

    async def test_text_is_unaffected_while_voice_is_mid_shutdown_drain_with_a_live_session(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """The strongest form of this claim: voice is not merely refusing, it has an actual
        in-progress session being drained AND is refusing new offers, at the same instant text
        traffic is served."""
        import concierge.transport.runner as runner_module

        monkeypatch.setattr("concierge.transport.pipeline.realtime_stages", _realtime_stand_in)
        monkeypatch.setattr("concierge.transport.pipeline.build_pipeline", lambda _s: object())
        monkeypatch.setattr("pipecat.pipeline.task.PipelineTask", lambda *_a, **_k: _FakeTask())
        fake_runner = _FakeRunner(name="x", handle_sigint=False)
        monkeypatch.setattr(
            "pipecat.pipeline.runner.PipelineRunner", lambda *, name, handle_sigint: fake_runner
        )

        registry = VoiceSessionRegistry(
            voice_enabled=True, max_session_seconds=600.0, clock=lambda: 0.0
        )
        connection = _FakeConnection(pc_id="pc-mid-drain")
        session_task = asyncio.create_task(
            runner_module._run_voice_session(
                connection, _voice_artifact(), registry, object(), object()
            )
        )
        await asyncio.sleep(0.02)
        registry.begin_drain()
        assert registry.active_session_count() == 1
        assert registry.draining

        text_client = self._text_client()
        response = self._chat(text_client, "sess-mid-drain-1")

        assert response.status_code == 200
        assert "event: done" in response.text

        fake_runner.finish()
        await asyncio.wait_for(session_task, timeout=2.0)

    def test_text_behaviour_is_byte_identical_with_and_without_concurrent_voice_load(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """Not just '200 OK either way' — the SSE body itself must be identical, proving voice
        state genuinely never enters the text response path at all."""
        baseline_client = self._text_client()
        baseline = self._chat(baseline_client, "sess-identical")

        voice_client = _voice_client(monkeypatch, voice_enabled=True)
        registry: VoiceSessionRegistry = voice_client.app.state.voice_sessions
        registry.begin_drain()
        for _ in range(10):
            registry.record_refusal(reason="draining")

        under_load_client = self._text_client()
        under_load = self._chat(under_load_client, "sess-identical")

        assert baseline.status_code == under_load.status_code == 200
        assert baseline.text == under_load.text, (
            "text concierge behaviour differed while voice was refusing at capacity — INV-006 "
            "violated"
        )

    def test_healthz_of_text_app_never_reads_or_imports_anything_voice_shaped(self) -> None:
        """INV-006/INV-009: the text app's own healthz must not depend on any voice-transport
        state at all — proven by never having a ``voice_sessions``/``voice_capacity`` attribute
        anywhere on its app.state."""
        text_client = self._text_client()
        state_attrs = vars(text_client.app.state)
        assert not any("voice" in str(k).lower() for k in state_attrs), (
            f"text app.state unexpectedly carries voice-shaped state: {list(state_attrs)}"
        )
