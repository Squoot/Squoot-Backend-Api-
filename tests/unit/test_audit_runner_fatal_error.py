"""Audit N2: a call ended by a fatal pipeline error is recorded as an error, not as a hang-up.

When the realtime vendor gives up (``realtime.py`` pushes a fatal ``ErrorFrame``), Pipecat cancels
the pipeline itself and ``PipelineRunner.run`` returns normally, so the session fell through to its
default ending, ``client_closed``; the path closing behind the cancel then made it
``caller_hung_up=true``. The call's ``on_pipeline_error`` handler now records ``error`` first (the
first reason recorded wins), so the capacity report and ``session_end`` both say ``error``. A
non-fatal error ends nothing.

Runs through the real app, its real offer route, Pipecat's real request handler, Pipecat's own
connection class and the real ``_run_voice_session``, with T-5's harness; the pipeline task double
raises ``on_pipeline_error`` the way Pipecat's worker does: handlers first, then, for a fatal
frame, the cancel.
"""

from __future__ import annotations

import asyncio
from typing import Any

import pytest
from pipecat.frames.frames import ErrorFrame

from concierge.config import get_settings
from concierge.observability.conversation_log import ConversationRecorder

from .test_vcr_t05_dead_path_signs import _LEASE, _settle, _until, _VoiceApp


@pytest.fixture(autouse=True)
def _clear_settings_cache(monkeypatch: pytest.MonkeyPatch) -> Any:
    monkeypatch.delenv("CONCIERGE_VOICE_GRACE_WINDOW_SECONDS", raising=False)
    get_settings.cache_clear()
    yield
    get_settings.cache_clear()


class _PipelineTask:
    """A pipeline task double with Pipecat's ``on_pipeline_error`` event."""

    def __init__(self) -> None:
        self.cancelled = False
        self.ended = asyncio.Event()
        self._handlers: dict[str, list[Any]] = {}

    def event_handler(self, name: str) -> Any:
        def _register(fn: Any) -> Any:
            self._handlers.setdefault(name, []).append(fn)
            return fn

        return _register

    async def cancel(self) -> None:
        self.cancelled = True
        self.ended.set()

    async def queue_frame(self, frame: Any) -> None:
        return None

    async def error_upstream(self, frame: ErrorFrame) -> None:
        """An ``ErrorFrame`` reaches the worker: every handler, then the cancel if it is fatal."""
        for handler in list(self._handlers.get("on_pipeline_error", [])):
            await handler(self, frame)
        if frame.fatal:
            await self.cancel()


def _voice_app(monkeypatch: pytest.MonkeyPatch) -> _VoiceApp:
    app = _VoiceApp(monkeypatch)

    def _task(*_args: Any, **_kwargs: Any) -> _PipelineTask:
        task = _PipelineTask()
        app.tasks.append(task)  # type: ignore[arg-type]
        return task

    monkeypatch.setattr("pipecat.pipeline.task.PipelineTask", _task)
    return app


def _session_ends(monkeypatch: pytest.MonkeyPatch) -> list[dict[str, Any]]:
    ends: list[dict[str, Any]] = []

    def _session_end(_self: ConversationRecorder, **fields: Any) -> None:
        ends.append(fields)

    monkeypatch.setattr(ConversationRecorder, "session_end", _session_end)
    return ends


async def test_a_fatal_vendor_error_ends_the_call_as_an_error(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    ends = _session_ends(monkeypatch)
    app = _voice_app(monkeypatch)
    try:
        peer = await app.start_call()
        task: Any = app.tasks[0]

        await task.error_upstream(
            ErrorFrame(error="realtime vendor unavailable: gave_up", fatal=True)
        )
        await peer.drop()  # the cancel takes the transport, and with it the path, down
        await _until(lambda: bool(app.reporter.reports))
        await _settle()

        assert app.reported() == [(_LEASE, "error")]
        assert len(ends) == 1
        assert ends[0]["reason"] == "error"
        assert ends[0]["caller_hung_up"] is False
    finally:
        await app.aclose()


async def test_a_non_fatal_error_ends_nothing(monkeypatch: pytest.MonkeyPatch) -> None:
    ends = _session_ends(monkeypatch)
    app = _voice_app(monkeypatch)
    try:
        await app.start_call()
        task: Any = app.tasks[0]

        await task.error_upstream(ErrorFrame(error="one tool call failed", fatal=False))
        await _settle()

        app.assert_live("after a non-fatal error")
        assert ends == []
    finally:
        await app.aclose()
