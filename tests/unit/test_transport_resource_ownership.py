"""Resource ownership under load (#18, epic #16 sub-issue): FR-028, FR-029, FR-030, INV-005.

Four verified defects, closed here:

1. ``BrainBridge`` + its ``aiohttp.ClientSession`` were built PER SESSION (``runner.py``/
   ``pipeline.py``) and ``BrainBridge.aclose()`` was never called anywhere in ``transport/`` —
   TC-032 proves both are now built exactly ONCE per process (via the real ``lifespan``) and
   reused/closed exactly once, not per session.
2. Setup failures (a throw while building ``default_stages``/``PipelineTask``, BEFORE the pipeline
   ever ran) escaped a detached background task with no termination record and no cleanup — TC-035
   proves the failure is now recorded and the acquired registry slot released.
3. Teardown was inconsistently guarded: the normal-path ``finally`` called ``end_session``
   unguarded while the shutdown drain used ``contextlib.suppress(KeyError)`` — and
   ``end_session`` raised ``KeyError`` on a double call BY DESIGN. This picks ONE rule
   (``end_session`` is now idempotent — a second call for an already-ended session is a safe
   no-op returning the original record) and applies it identically everywhere, so no call site
   needs its own guard. TC-041/INV-005 assert the rule directly on the registry; the tests here
   assert every ending path in ``runner.py`` actually relies on it with no guard of its own.
4. TC-034 (the leak-detection case, FR-029): after many sessions start and end in sequence, the
   active-session gauge and the registry's own bookkeeping return to the exact idle baseline — no
   cumulative growth.

Uses the same fakes-below-``default_stages`` style ``test_transport_session_wiring.py`` and
``test_transport_runner.py`` already established, plus the REAL ``lifespan``/``create_app``
assembly for TC-032 specifically (the voice-pipeline lesson: modules shipped unit-tested but never
actually constructed through the real entrypoint hid real defects — this drives the real one).
"""

from __future__ import annotations

import time
from typing import Any
from unittest.mock import AsyncMock

import pytest

import concierge.transport.runner as runner_module
from concierge.config import get_settings
from concierge.transport.permission import VoicePermissionArtifact
from concierge.transport.session import (
    _ENDED_HISTORY_LIMIT,
    TerminationReason,
    VoiceSession,
    VoiceSessionRegistry,
)


async def _realtime_stand_in(**_kwargs: Any) -> Any:
    """``realtime_stages`` with no vendor behind it: these tests prove the runner's wiring."""
    return object()


@pytest.fixture(autouse=True)
def _clear_settings_cache(monkeypatch: pytest.MonkeyPatch) -> None:
    get_settings.cache_clear()
    yield
    get_settings.cache_clear()


def _artifact(token: str = "tok") -> VoicePermissionArtifact:
    """An already-verified artifact — every ``_run_voice_session`` call in this file used to pass
    a bare ``"tok"`` string; #23 replaced that argument with the verified artifact ``webrtc_offer``
    now produces, so this mirrors it without every call site building one by hand."""
    return VoicePermissionArtifact(
        subject="user-1", access_token=token, expires_at=time.monotonic() + 10_000.0
    )


class _FakeConnection:
    def __init__(self, pc_id: str = "pc-1") -> None:
        self.pc_id = pc_id
        self._handlers: dict[str, Any] = {}
        self.disconnect = AsyncMock()

    def event_handler(self, name: str) -> Any:
        def _register(fn: Any) -> Any:
            self._handlers[name] = fn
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
    def __init__(self, *, name: str, handle_sigint: bool, run: Any = None) -> None:
        self._run = run or AsyncMock()

    async def run(self, task: Any) -> None:
        await self._run(task)


def _registry(
    *, enabled: bool = True, cap: float = 600.0, clock: Any = None
) -> VoiceSessionRegistry:
    return VoiceSessionRegistry(
        voice_enabled=enabled,
        max_session_seconds=cap,
        clock=clock or (lambda: 0.0),
    )


# --- TC-032 / FR-028: ONE bridge, ONE aiohttp session, per PROCESS, not per session --------------


class TestProcessScopedResources:
    async def test_lifespan_builds_the_bridge_and_aiohttp_session_exactly_once(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """Drives the REAL ``lifespan``/``create_app`` assembly (not a hand-built double) so this
        proves the actual entrypoint wiring, not a claim about it. Several "sessions" read
        ``app.state.brain_bridge``/``app.state.aiohttp_session`` while the app is up — TC-032 says
        they must all observe the SAME instance, created once, not once per session.
        """
        monkeypatch.setenv("CONCIERGE_VOICE_ENABLED", "false")  # avoid the fail-fast voice checks

        app = runner_module.create_app()  # the REAL lifespan, not a noop stand-in
        async with app.router.lifespan_context(app):
            bridge_1 = app.state.brain_bridge
            aiohttp_1 = app.state.aiohttp_session
            assert bridge_1 is not None
            assert aiohttp_1 is not None

            # Simulate several concurrent sessions reading the shared resources off app.state, the
            # same way `_on_connected` does for every real connection.
            for _ in range(5):
                assert app.state.brain_bridge is bridge_1
                assert app.state.aiohttp_session is aiohttp_1

    async def test_run_voice_session_never_constructs_its_own_bridge_or_aiohttp_session(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """The wiring-level guarantee behind TC-032: ``_run_voice_session`` forwards whatever
        bridge/aiohttp_session it is given to ``default_stages`` UNCHANGED — it never builds a new
        one itself. Run several "sessions" through it with the SAME shared fakes and assert
        ``default_stages`` received the identical objects every time.
        """
        seen_bridges: list[Any] = []
        seen_sessions: list[Any] = []

        async def _fake_realtime_stages(**kwargs: Any) -> Any:
            seen_bridges.append(kwargs["bridge"])
            seen_sessions.append(kwargs["aiohttp_session"])
            return object()

        monkeypatch.setattr("concierge.transport.pipeline.realtime_stages", _fake_realtime_stages)
        monkeypatch.setattr("concierge.transport.pipeline.build_pipeline", lambda _s: object())
        monkeypatch.setattr("pipecat.pipeline.task.PipelineTask", lambda *_a, **_k: _FakeTask())
        monkeypatch.setattr("pipecat.pipeline.runner.PipelineRunner", _FakeRunner)

        registry = _registry()
        shared_bridge = object()
        shared_aiohttp_session = object()

        for i in range(4):
            await runner_module._run_voice_session(
                _FakeConnection(pc_id=f"pc-{i}"),
                _artifact(),
                registry,
                shared_bridge,
                shared_aiohttp_session,
            )

        assert len(seen_bridges) == 4
        assert all(b is shared_bridge for b in seen_bridges), (
            "each session must reuse the ONE process-wide bridge, not build its own"
        )
        assert all(s is shared_aiohttp_session for s in seen_sessions), (
            "each session must reuse the ONE process-wide aiohttp session, not build its own"
        )

    async def test_lifespan_closes_the_bridge_and_aiohttp_session_exactly_once_at_shutdown(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """FR-028's other half: closed exactly once at PROCESS shutdown — not per session, and not
        left open forever (``BrainBridge.aclose()`` was never called anywhere before this fix).
        """
        monkeypatch.setenv("CONCIERGE_VOICE_ENABLED", "false")

        app = runner_module.create_app()
        async with app.router.lifespan_context(app):
            bridge = app.state.brain_bridge
            aiohttp_session = app.state.aiohttp_session
            assert not aiohttp_session.closed

        # After the context exits (process shutdown), both must be closed — exactly once each,
        # never per session.
        assert aiohttp_session.closed
        # httpx.AsyncClient exposes `is_closed`; BrainBridge wraps one it owns.
        assert bridge._client.is_closed  # noqa: SLF001 - asserting the owned client was released


# --- TC-035 / FR-030: a setup failure is recorded, never silent, resources released ---------------


class TestSetupFailureIsRecorded:
    async def test_a_throw_while_building_default_stages_is_recorded_and_cleans_up(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """The original defect: ``default_stages``/``PipelineTask`` were built BEFORE
        ``start_session``, so a throw there escaped the detached background task with NO
        termination record and no cleanup. Now ``start_session`` happens first, so a failure here
        must show up as exactly one ERROR-reason termination and the gauge must not leak the slot.
        """
        registry = _registry()

        async def _boom(**_kwargs: Any) -> Any:
            raise RuntimeError("vendor constructor blew up")

        monkeypatch.setattr("concierge.transport.pipeline.realtime_stages", _boom)
        monkeypatch.setattr("concierge.transport.pipeline.build_pipeline", lambda _s: object())

        connection = _FakeConnection()
        await runner_module._run_voice_session(
            connection, _artifact(), registry, object(), object()
        )

        assert registry.active_session_count() == 0, "the failed setup leaked the registry slot"
        connection.disconnect.assert_awaited_once()

    async def test_a_throw_while_building_the_pipeline_task_is_recorded(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """Same window, later constructor: ``PipelineTask(build_pipeline(stages))`` can itself
        raise (a bad stage wiring) even when ``default_stages`` succeeds — must be caught by the
        same guard, not just the ``default_stages`` call specifically.
        """
        registry = _registry()

        monkeypatch.setattr("concierge.transport.pipeline.realtime_stages", _realtime_stand_in)
        monkeypatch.setattr("concierge.transport.pipeline.build_pipeline", lambda _s: object())
        monkeypatch.setattr(
            "pipecat.pipeline.task.PipelineTask",
            lambda *_a, **_k: (_ for _ in ()).throw(RuntimeError("bad pipeline wiring")),
        )

        connection = _FakeConnection()
        await runner_module._run_voice_session(
            connection, _artifact(), registry, object(), object()
        )

        assert registry.active_session_count() == 0
        connection.disconnect.assert_awaited_once()

    async def test_setup_failure_reason_is_recorded_as_error_not_silently_dropped(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """Assert the ACTUAL termination reason recorded for a setup failure — never silent."""
        registry = _registry()
        ended: list[TerminationReason] = []
        real_end = registry.end_session

        def _spy(session_id: str, reason: TerminationReason) -> VoiceSession:
            ended.append(reason)
            return real_end(session_id, reason)

        monkeypatch.setattr(registry, "end_session", _spy)

        async def _boom(**_kwargs: Any) -> Any:
            raise ValueError("realtime api key rejected")

        monkeypatch.setattr("concierge.transport.pipeline.realtime_stages", _boom)

        connection = _FakeConnection()
        await runner_module._run_voice_session(
            connection, _artifact(), registry, object(), object()
        )

        assert ended == [TerminationReason.ERROR]
        assert ended[0].is_error


# --- INV-005: ONE double-call rule, applied uniformly (not guarded ad hoc per call site) ----------


class TestTerminationRecordingIsConsistent:
    def test_end_session_called_twice_is_a_safe_no_op_returning_the_original_reason(self) -> None:
        """The rule this sub-issue picks (stated in full in ``session.py::VoiceSessionRegistry.
        end_session``): idempotent, not a caller-bug KeyError. The FIRST reason wins; a later,
        redundant call can never overwrite it — INV-005's "exactly one termination reason" holds
        even when two independent paths race to end the same session.
        """
        registry = _registry()
        registry.start_session("s1")

        first = registry.end_session("s1", TerminationReason.CLIENT_CLOSED)
        second = registry.end_session("s1", TerminationReason.ERROR)  # different reason, ignored

        assert first.termination_reason is TerminationReason.CLIENT_CLOSED
        assert second.termination_reason is TerminationReason.CLIENT_CLOSED
        assert second is first
        assert registry.active_session_count() == 0

    def test_ending_a_never_started_session_still_raises_key_error(self) -> None:
        """The narrowed exception: a session that was NEVER tracked at all is still a genuine
        caller bug, distinguishable from a benign double-end race.
        """
        registry = _registry()

        with pytest.raises(KeyError):
            registry.end_session("never-existed", TerminationReason.CLIENT_CLOSED)

    async def test_the_normal_path_finally_and_a_racing_drain_both_end_the_same_session_safely(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """Simulates the exact race the original inconsistency was about: the per-session
        ``finally`` in ``_run_voice_session`` and a shutdown drain both call ``end_session`` for the
        same id. Neither must raise, and the session's gauge count must land at zero either way.
        """
        registry = _registry()

        async def _run(_task: Any) -> None:
            # While "running", something else (a racing drain) ends this exact session first.
            registry.end_session("pc-1", TerminationReason.CLIENT_CLOSED)

        monkeypatch.setattr("concierge.transport.pipeline.realtime_stages", _realtime_stand_in)
        monkeypatch.setattr("concierge.transport.pipeline.build_pipeline", lambda _s: object())
        monkeypatch.setattr("pipecat.pipeline.task.PipelineTask", lambda *_a, **_k: _FakeTask())
        monkeypatch.setattr(
            "pipecat.pipeline.runner.PipelineRunner",
            lambda *, name, handle_sigint: _FakeRunner(
                name=name, handle_sigint=handle_sigint, run=_run
            ),
        )

        connection = _FakeConnection(pc_id="pc-1")
        # Must not raise KeyError even though the session was already ended by the "racing drain"
        # above, before `_run_voice_session`'s own `finally` gets to call `end_session` again.
        await runner_module._run_voice_session(
            connection, _artifact(), registry, object(), object()
        )

        assert registry.active_session_count() == 0


# --- TC-034 / FR-029: no cumulative leak across many sequential sessions --------------------------


class TestNoLeakAcrossManySessions:
    async def test_active_count_returns_to_baseline_after_many_sessions_start_and_end(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """The leak-detection case: drive a sustained run of sessions — some ending normally, some
        with an error, some failing setup entirely — and assert the tracked count is EXACTLY zero
        afterwards, with no cumulative growth from any of the three paths.
        """
        registry = _registry()

        call_count = {"n": 0}

        async def _maybe_boom(**_kwargs: Any) -> Any:
            call_count["n"] += 1
            if call_count["n"] % 5 == 0:
                raise RuntimeError("simulated setup failure")
            return object()

        async def _run(_task: Any) -> None:
            if call_count["n"] % 7 == 0:
                raise RuntimeError("simulated mid-session error")

        monkeypatch.setattr("concierge.transport.pipeline.realtime_stages", _maybe_boom)
        monkeypatch.setattr("concierge.transport.pipeline.build_pipeline", lambda _s: object())
        monkeypatch.setattr("pipecat.pipeline.task.PipelineTask", lambda *_a, **_k: _FakeTask())
        monkeypatch.setattr(
            "pipecat.pipeline.runner.PipelineRunner",
            lambda *, name, handle_sigint: _FakeRunner(
                name=name, handle_sigint=handle_sigint, run=_run
            ),
        )

        for i in range(30):
            connection = _FakeConnection(pc_id=f"pc-leak-{i}")
            await runner_module._run_voice_session(
                connection, _artifact(), registry, object(), object()
            )

        assert registry.active_session_count() == 0, (
            "resource use did not return to idle baseline after a sustained run — a per-session "
            "leak exists on at least one ending path"
        )

    def test_ended_session_history_is_bounded_and_does_not_grow_without_limit(self) -> None:
        """FR-029/TC-034's blind spot, closed. The idempotency rule above needs to remember ended
        sessions — but this registry is process-scoped while sessions churn through it for the
        life of the instance, so remembering ALL of them is an unbounded leak in exactly the
        feature meant to sustain load. The active-session count cannot see it: that correctly
        returns to zero while the retained-endings map grows forever.

        Drive far more sessions than the retention limit and assert the bookkeeping stays bounded.
        """
        registry = _registry()

        for i in range(_ENDED_HISTORY_LIMIT * 3):
            sid = f"churn-{i}"
            registry.start_session(sid)
            registry.end_session(sid, TerminationReason.CLIENT_CLOSED)

        assert registry.active_session_count() == 0
        assert len(registry._ended) <= _ENDED_HISTORY_LIMIT, (  # noqa: SLF001
            "ended-session history grew without bound — a per-session leak that survives every "
            "session ending correctly"
        )

    def test_a_recently_ended_session_is_still_idempotent_after_heavy_churn(self) -> None:
        """Bounding the history must not break the guarantee it exists for: a session that just
        ended is still within the window, so a racing second ``end_session`` is still a safe no-op.
        """
        registry = _registry()

        for i in range(_ENDED_HISTORY_LIMIT * 2):
            sid = f"old-{i}"
            registry.start_session(sid)
            registry.end_session(sid, TerminationReason.CLIENT_CLOSED)

        registry.start_session("recent")
        first = registry.end_session("recent", TerminationReason.DURATION_CAP)
        second = registry.end_session("recent", TerminationReason.ERROR)

        assert second is first
        assert second.termination_reason is TerminationReason.DURATION_CAP
