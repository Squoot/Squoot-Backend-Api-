"""Call setup never stalls another call (`voice-connection-resilience` T-20, #204).

Driven through the real ``realtime_stages`` — the one function the voice runner's offer path
calls to build a call — with fakes only at the vendor boundaries it already reaches:

- the speech-vendor reachability probe (``websockets.asyncio.client.connect``),
- the context fetch's HTTP client (the process-wide ``aiohttp.ClientSession`` passed in),
- the voice-activity model (``pipecat.audio.vad.silero.SileroVADAnalyzer``), whose real
  constructor loads an ONNX model synchronously.

Covers FR-024 (TC-024), FR-066 (TC-083), FR-025 (TC-025) and NFR-001.
"""

from __future__ import annotations

import asyncio
import contextlib
import time
from typing import Any
from unittest.mock import AsyncMock, MagicMock

import pytest

from concierge.transport.bridge import BrainBridge
from concierge.transport.credentials import SessionCredential, VoiceCredentialBinding

_PROBE_SECONDS = 0.3
"""TC-024's reachability check duration."""

_SLOW_MODEL_LOAD_SECONDS = 0.2
"""A slow voice-activity model load: a blocking, CPU-bound constructor, like Silero's ONNX load."""

_MAX_STALL_SECONDS = 0.020
"""NFR-001: the longest event-loop stall allowed while a call sets up."""

_LAG_TICK_SECONDS = 0.002


def _binding() -> VoiceCredentialBinding:
    return VoiceCredentialBinding(
        SessionCredential(token="tok", subject="user-1", expires_at=10_000.0),
        clock=lambda: 0.0,
    )


class _Probe:
    """The vendor reachability probe: an async-context-managed WebSocket handshake that takes
    ``seconds`` and then either opens or raises, the way ``websockets`` does."""

    def __init__(self, log: list[str], *, seconds: float, fail: bool = False) -> None:
        self._log = log
        self._seconds = seconds
        self._fail = fail
        self.calls = 0

    def connect(self, *_a: Any, **_k: Any) -> _Probe:
        self.calls += 1
        return self

    async def __aenter__(self) -> _Probe:
        self._log.append("probe_started")
        await asyncio.sleep(self._seconds)
        if self._fail:
            self._log.append("probe_failed")
            raise ConnectionRefusedError("speech vendor unreachable")
        self._log.append("probe_finished")
        return self

    async def __aexit__(self, *_exc: Any) -> None:
        return None

    async def close(self) -> None:
        return None


class _ContextResponse:
    """One ``aiohttp`` response context. Entering it is the fetch going on the wire; it answers
    after ``seconds`` (or never, until cancelled, with ``hang=True``)."""

    def __init__(self, log: list[str], *, seconds: float, hang: bool) -> None:
        self._log = log
        self._seconds = seconds
        self._hang = hang
        self.status = 200
        self.cancelled = False
        self.completed = False

    async def __aenter__(self) -> _ContextResponse:
        self._log.append("fetch_started")
        try:
            if self._hang:
                await asyncio.Event().wait()
            await asyncio.sleep(self._seconds)
        except asyncio.CancelledError:
            self.cancelled = True
            self._log.append("fetch_cancelled")
            raise
        self.completed = True
        self._log.append("fetch_finished")
        return self

    async def __aexit__(self, *_exc: Any) -> None:
        return None

    async def json(self) -> Any:
        return {"display_name": "Radik", "bookings": []}


class _ContextSession:
    """The process-wide ``aiohttp.ClientSession`` the context fetch reuses."""

    def __init__(self, log: list[str], *, seconds: float = 0.0, hang: bool = False) -> None:
        self.response = _ContextResponse(log, seconds=seconds, hang=hang)
        self.calls = 0

    def get(self, url: str, *, headers: dict[str, str], timeout: Any) -> _ContextResponse:
        self.calls += 1
        return self.response


class _SlowVad:
    """Stands in for ``SileroVADAnalyzer``: its constructor blocks the calling thread for
    ``_SLOW_MODEL_LOAD_SECONDS``, as the real model load does."""

    constructed = 0

    def __init__(self, *_a: Any, **_k: Any) -> None:
        time.sleep(_SLOW_MODEL_LOAD_SECONDS)
        type(self).constructed += 1


async def _setup_call(
    monkeypatch: pytest.MonkeyPatch, probe: _Probe, context: _ContextSession
) -> Any:
    from concierge.transport.pipeline import realtime_stages

    monkeypatch.setattr("websockets.asyncio.client.connect", probe.connect)
    return await realtime_stages(
        session_id="pc_3f1c9a2e-5b7d-4e8a-9c1f-2a6b8d0e4f17",
        credential=_binding(),
        realtime_api_key="rt-key",
        realtime_base_url="",
        realtime_model="gpt-realtime-2.1",
        bridge=BrainBridge("http://brain.test", client=AsyncMock()),
        webrtc_connection=MagicMock(),
        aiohttp_session=context,  # type: ignore[arg-type]
        context_base_url="http://concierge.test",
    )


async def _max_loop_stall(stop: asyncio.Event) -> float:
    """A concurrent loop-lag probe: how late the loop ever ran a short timer, until ``stop``."""
    worst = 0.0
    while not stop.is_set():
        start = time.perf_counter()
        await asyncio.sleep(_LAG_TICK_SECONDS)
        worst = max(worst, time.perf_counter() - start - _LAG_TICK_SECONDS)
    return worst


async def _stall_during(coro: Any) -> tuple[Any, float]:
    stop = asyncio.Event()
    lag = asyncio.create_task(_max_loop_stall(stop))
    await asyncio.sleep(_LAG_TICK_SECONDS * 2)
    try:
        result = await coro
    finally:
        stop.set()
    return result, await lag


async def test_tc024_context_fetch_starts_before_the_reachability_check_finishes(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """FR-024 (TC-024): with a 300 ms reachability check, the caller's context fetch is already
    on the wire before that check finishes — setup does not run them in series."""
    monkeypatch.setattr("pipecat.audio.vad.silero.SileroVADAnalyzer", MagicMock)
    log: list[str] = []
    probe = _Probe(log, seconds=_PROBE_SECONDS)
    context = _ContextSession(log)

    stages = await asyncio.wait_for(_setup_call(monkeypatch, probe, context), timeout=5)

    assert stages is not None
    assert probe.calls == 1
    assert context.calls == 1
    assert "probe_finished" in log and "fetch_started" in log, log
    assert log.index("fetch_started") < log.index("probe_finished"), (
        f"the context fetch waited for the reachability check: {log}"
    )


async def test_tc083_failed_reachability_check_cancels_the_in_flight_context_fetch(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """FR-066 (TC-083): a reachability check that fails while the context fetch is in flight
    refuses the call AND cancels that fetch; no task of the setup is left running."""
    monkeypatch.setattr("pipecat.audio.vad.silero.SileroVADAnalyzer", MagicMock)
    log: list[str] = []
    probe = _Probe(log, seconds=0.05, fail=True)
    context = _ContextSession(log, hang=True)
    before = asyncio.all_tasks()

    refused: BaseException | None = None
    try:
        await asyncio.wait_for(_setup_call(monkeypatch, probe, context), timeout=5)
    except TimeoutError:
        raise
    except Exception as exc:  # a TaskGroup surfaces the probe's error inside an ExceptionGroup
        refused = exc

    left_running = [t for t in asyncio.all_tasks() - before if not t.done()]
    for task in left_running:
        task.cancel()
        with contextlib.suppress(BaseException):
            await task

    assert refused is not None, "a failed reachability check must still refuse the call"
    assert probe.calls == 1
    assert context.calls == 1, f"the context fetch never went on the wire: {log}"
    assert log.index("fetch_started") < log.index("probe_failed"), log
    assert context.response.cancelled, f"the in-flight context fetch was not cancelled: {log}"
    assert not context.response.completed
    assert left_running == [], f"setup left tasks running: {left_running}"


async def test_tc025a_slow_voice_activity_model_load_never_stalls_the_loop(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """FR-025 (TC-025): given a slow voice-activity model load, a concurrent loop-lag probe never
    stalls more than 20 ms while a call sets up, and the call still gets that model."""
    log: list[str] = []
    monkeypatch.setattr("pipecat.audio.vad.silero.SileroVADAnalyzer", _SlowVad)
    # A first call warms every import, so the measured call stalls only on what it does itself.
    await _setup_call(monkeypatch, _Probe(log, seconds=0.0), _ContextSession(log))
    built = _SlowVad.constructed

    stages, stall = await _stall_during(
        _setup_call(monkeypatch, _Probe(log, seconds=0.0), _ContextSession(log))
    )

    assert _SlowVad.constructed == built + 1, "the call never loaded its voice-activity model"
    assert isinstance(stages.vad_analyzer, _SlowVad)
    assert stall <= _MAX_STALL_SECONDS, (
        f"the model load stalled the event loop for {stall * 1000:.1f} ms"
    )


async def test_tc025b_model_load_and_context_fetch_together_stall_at_most_20ms(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """NFR-001 (TC-025): across both setup steps — loading the voice-activity model and fetching
    the caller's context (100 ms) — the longest event-loop stall is at most 20 ms."""
    log: list[str] = []
    monkeypatch.setattr("pipecat.audio.vad.silero.SileroVADAnalyzer", _SlowVad)
    await _setup_call(monkeypatch, _Probe(log, seconds=0.0), _ContextSession(log))
    built = _SlowVad.constructed
    log.clear()
    context = _ContextSession(log, seconds=0.1)

    stages, stall = await _stall_during(_setup_call(monkeypatch, _Probe(log, seconds=0.0), context))

    assert context.calls == 1 and context.response.completed, log
    assert _SlowVad.constructed == built + 1
    assert isinstance(stages.vad_analyzer, _SlowVad)
    assert stall <= _MAX_STALL_SECONDS, f"setup stalled the event loop for {stall * 1000:.1f} ms"
