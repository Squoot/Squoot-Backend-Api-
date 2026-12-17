"""The session registry is actually driven by a real session (FR-014/021/022/023/024, TC-014/021/022/024).

``session.py`` implemented the duration cap, the kill switch, the active-session gauge and vendor
usage — and `runner.py` never instantiated it. In production that meant: no cap (a stuck call ran
forever), no gauge (FR-024 autoscaling had nothing to scale on), no termination record, and a
*second* kill-switch implementation reading ``settings.voice_enabled`` directly, free to drift from
the registry's.

These tests drive ``_run_voice_session`` with the vendor layer faked and assert the lifecycle
bookkeeping actually happens.
"""

from __future__ import annotations

import asyncio
import time
from typing import Any
from unittest.mock import AsyncMock

import pytest

import concierge.transport.runner as runner_module
from concierge.transport.permission import VoicePermissionArtifact
from concierge.transport.session import (
    TerminationReason,
    VoiceSession,
    VoiceSessionRegistry,
)


async def _realtime_stand_in(**_kwargs: Any) -> Any:
    """``realtime_stages`` with no vendor behind it: these tests prove the runner's wiring."""
    return object()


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
        self.spoken: list[Any] = []

    async def cancel(self) -> None:
        self.cancelled = True

    async def queue_frame(self, frame: Any) -> None:
        self.spoken.append(frame)


def _patch_vendor_layer(monkeypatch: pytest.MonkeyPatch, *, task: _FakeTask, run: Any) -> None:
    """Fake everything below the session lifecycle: no vendors, no network, no real pipeline."""

    class _FakeRunner:
        def __init__(self, *, name: str, handle_sigint: bool) -> None: ...

        async def run(self, task: Any) -> None:
            await run(task)

    monkeypatch.setattr("concierge.transport.pipeline.realtime_stages", _realtime_stand_in)
    monkeypatch.setattr("concierge.transport.pipeline.build_pipeline", lambda _s: object())
    monkeypatch.setattr("pipecat.pipeline.task.PipelineTask", lambda *_a, **_k: task)
    monkeypatch.setattr("pipecat.pipeline.runner.PipelineRunner", _FakeRunner)


def _registry(
    *, enabled: bool = True, cap: float = 600.0, clock: Any = None
) -> VoiceSessionRegistry:
    return VoiceSessionRegistry(
        voice_enabled=enabled,
        max_session_seconds=cap,
        clock=clock or (lambda: 0.0),
    )


async def _run_session(connection: Any, token: str, registry: VoiceSessionRegistry) -> None:
    """``_run_voice_session`` now also takes the process-wide bridge/aiohttp session (FR-028) —
    every test in this file fakes the vendor layer below ``default_stages`` anyway, so a plain
    placeholder object is all either argument needs to be here.

    ``token`` here plays the role the ALREADY-VERIFIED artifact's ``access_token`` claim plays in
    production (#23) — wrapped into a :class:`VoicePermissionArtifact` so this file's many
    call sites keep their simple ``"tok"``-string shape without every one of them constructing an
    artifact by hand.
    """
    artifact = VoicePermissionArtifact(
        subject="user-1", access_token=token, expires_at=time.monotonic() + 10_000.0
    )
    await runner_module._run_voice_session(connection, artifact, registry, object(), object())


@pytest.mark.asyncio
async def test_a_session_is_tracked_while_it_runs_and_released_when_it_ends(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """FR-024/TC-024: the gauge autoscaling reads must reflect reality at both ends."""
    counts: list[int] = []
    registry = _registry()

    async def _run(_task: Any) -> None:
        counts.append(registry.active_session_count())

    _patch_vendor_layer(monkeypatch, task=_FakeTask(), run=_run)

    await _run_session(_FakeConnection(), "tok", registry)

    assert counts == [1], "the session was not tracked while it was running"
    assert registry.active_session_count() == 0, "the finished session leaked into the gauge"


@pytest.mark.asyncio
async def test_a_failed_session_is_still_released_and_recorded_as_an_error(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """FR-021: an exception must not leak the gauge, and must be distinguishable from a cap."""
    registry = _registry()
    ended: list[VoiceSession] = []
    real_end = registry.end_session

    def _spy(session_id: str, reason: TerminationReason) -> VoiceSession:
        session = real_end(session_id, reason)
        ended.append(session)
        return session

    monkeypatch.setattr(registry, "end_session", _spy)

    async def _run(_task: Any) -> None:
        raise RuntimeError("vendor blew up")

    _patch_vendor_layer(monkeypatch, task=_FakeTask(), run=_run)

    await _run_session(_FakeConnection(), "tok", registry)

    assert registry.active_session_count() == 0
    assert [s.termination_reason for s in ended] == [TerminationReason.ERROR]
    assert ended[0].termination_reason is not None
    assert ended[0].termination_reason.is_error


@pytest.mark.asyncio
async def test_the_kill_switch_refuses_a_session_that_races_the_config_flip(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """FR-023/INV-005: disabled means no session starts, even if the offer already got through.

    The refusal happens before any vendor stage or ``PipelineTask`` is even constructed (FR-030's
    setup-failure window starts AFTER ``start_session`` succeeds, and the kill switch is checked
    first) — so there is no pipeline task to cancel, only the WebRTC connection itself to drop.
    """
    registry = _registry(enabled=False)
    task = _FakeTask()
    ran = AsyncMock()

    _patch_vendor_layer(monkeypatch, task=task, run=ran)

    connection = _FakeConnection()
    await _run_session(connection, "tok", registry)

    assert registry.active_session_count() == 0
    ran.assert_not_awaited()
    connection.disconnect.assert_awaited_once()


@pytest.mark.asyncio
async def test_the_duration_cap_ends_a_running_session_with_a_spoken_notice(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """FR-014/TC-014: a call that overruns is ended by the cap, and the user is told why.

    The clock is hand-cranked and the poll interval is squeezed to near-zero, so this asserts the
    real watcher logic without a real wait.
    """
    now = {"t": 0.0}
    registry = _registry(cap=30.0, clock=lambda: now["t"])
    task = _FakeTask()

    monkeypatch.setattr(runner_module, "_CAP_POLL_SECONDS", 0.001)

    async def _run(_task: Any) -> None:
        # Let the watcher poll, then push the clock past the cap and wait for it to act.
        now["t"] = 31.0
        for _ in range(200):
            await asyncio.sleep(0.001)
            if task.cancelled:
                return

    _patch_vendor_layer(monkeypatch, task=task, run=_run)

    await _run_session(_FakeConnection(), "tok", registry)

    assert task.cancelled, "the duration cap never ended the session"
    spoken = " ".join(getattr(f, "text", "") for f in task.spoken)
    assert "maximum length" in spoken, "the cap ended the call silently, with no notice"
    assert registry.active_session_count() == 0


@pytest.mark.asyncio
async def test_a_cap_ending_is_recorded_as_a_cap_not_an_error(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """SC-007/FR-021/TC-021: "we hit the cap" and "something broke" must stay distinguishable."""
    now = {"t": 0.0}
    registry = _registry(cap=30.0, clock=lambda: now["t"])
    task = _FakeTask()
    ended: list[TerminationReason] = []
    real_end = registry.end_session

    def _spy(session_id: str, reason: TerminationReason) -> VoiceSession:
        ended.append(reason)
        return real_end(session_id, reason)

    monkeypatch.setattr(registry, "end_session", _spy)
    monkeypatch.setattr(runner_module, "_CAP_POLL_SECONDS", 0.001)

    async def _run(_task: Any) -> None:
        now["t"] = 31.0
        for _ in range(200):
            await asyncio.sleep(0.001)
            if task.cancelled:
                return

    _patch_vendor_layer(monkeypatch, task=task, run=_run)

    await _run_session(_FakeConnection(), "tok", registry)

    assert ended == [TerminationReason.DURATION_CAP]
    assert not ended[0].is_error


@pytest.mark.asyncio
async def test_a_normal_session_is_not_ended_by_the_cap_watcher(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The watcher must not fire on a session that finishes well inside its cap."""
    registry = _registry(cap=600.0)
    task = _FakeTask()

    monkeypatch.setattr(runner_module, "_CAP_POLL_SECONDS", 0.001)

    async def _run(_task: Any) -> None:
        await asyncio.sleep(0.01)

    _patch_vendor_layer(monkeypatch, task=task, run=_run)

    await _run_session(_FakeConnection(), "tok", registry)

    assert not task.cancelled
    # `task.spoken` legitimately carries the FR-017 connect greeting (queued unconditionally by
    # `_run_voice_session` for every session, cap-watcher notwithstanding) — what this test asserts
    # is that the CAP-SPECIFIC notice was never spoken, i.e. the watcher never fired.
    spoken = " ".join(getattr(f, "text", "") for f in task.spoken)
    assert "maximum length" not in spoken, "a within-cap session was told it had run out of time"
