"""``--concurrency N``: repetitions run side by side, each in its own stub world, thread and
clock, and the report and the record come out as a sequential run's would. Driven through
``run.main`` on the real graph with a scripted model whose calls finish in a random order."""

from __future__ import annotations

import asyncio
import json
import random
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import pytest
from langchain_core.messages import AIMessage

from concierge.evals import run as run_module
from concierge.evals.run import main, pinned_clock

HOLD_MONDAY_3PM = {
    "name": "hold_create_booking",
    "args": {
        "business_id": "biz_salon_1",
        "service": "Men's Haircut",
        "staff_name": "Marcus",
        "start_at": "2026-07-20T15:00:00",
        "location_id": "loc_bne_valley",
    },
    "id": "call_hold_1",
    "type": "tool_call",
}
SEARCH = {
    "name": "search_providers",
    "args": {"query": "Sharp"},
    "id": "call_search_1",
    "type": "tool_call",
}


class Overlap:
    """How many model calls were in flight at once, at most."""

    def __init__(self) -> None:
        self.now = 0
        self.peak = 0


class SlowScriptedModel:
    """Each graph's own queue of answers, each after a random short wait, so repetitions that
    run side by side finish in a different order from the one they started in."""

    def __init__(self, responses: list[AIMessage], overlap: Overlap, rng: random.Random) -> None:
        self._responses = list(responses)
        self._overlap = overlap
        self._rng = rng

    async def ainvoke(self, messages: Any, config: Any = None, **kwargs: Any) -> AIMessage:
        self._overlap.now += 1
        self._overlap.peak = max(self._overlap.peak, self._overlap.now)
        try:
            await asyncio.sleep(self._rng.uniform(0, 0.02))
        finally:
            self._overlap.now -= 1
        if self._responses:
            return self._responses.pop(0)
        return AIMessage(content="Anything else?")


def _factory(overlap: Overlap, seed: int) -> Any:
    rng = random.Random(seed)
    script = [
        AIMessage(content="", tool_calls=[SEARCH]),
        AIMessage(content="", tool_calls=[HOLD_MONDAY_3PM]),
        AIMessage(content="Booked, Monday at 3pm with Marcus."),
    ]
    return lambda tier, tools: SlowScriptedModel(script, overlap, rng)


#: What differs between two runs of the same thing by nature: identity, time and wall clock.
_VOLATILE = {"run_id", "started_at", "git_commit"}


def _stable(value: Any) -> Any:
    if isinstance(value, dict):
        return {
            k: _stable(v)
            for k, v in value.items()
            if k not in _VOLATILE
            and not any(w in k for w in ("second", "latency", "duration", "_p50", "_p90"))
        }
    if isinstance(value, list):
        return [_stable(v) for v in value]
    return value


def _run(tmp_path: Path, name: str, concurrency: int, overlap: Overlap) -> tuple[str, Any]:
    out_dir = tmp_path / name
    code = main(
        [
            "-k",
            "2",
            "--golden",
            "v3",
            "--rubric",
            "Cancel & reschedule",
            "--trace",
            "--concurrency",
            str(concurrency),
        ],
        model_factory=_factory(overlap, seed=concurrency),
        record_dir=out_dir,
    )
    assert code in (0, 1)
    (path,) = out_dir.glob("*.json")
    return path.read_text(encoding="utf-8"), code


def test_a_concurrent_run_records_what_a_sequential_one_does(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    alone, together = Overlap(), Overlap()

    sequential, code_1 = _run(tmp_path, "one", 1, alone)
    report_1 = capsys.readouterr().out
    concurrent, code_4 = _run(tmp_path, "four", 4, together)
    report_4 = capsys.readouterr().out

    assert alone.peak == 1
    assert together.peak > 1, "the repetitions did run side by side"
    assert code_1 == code_4
    first, second = json.loads(sequential), json.loads(concurrent)
    assert len(first["scenario_outcomes"]) > 2
    assert _stable(first) == _stable(second)

    def verdict_lines(report: str) -> list[str]:
        keep = ("[PASSED]", "[FAILED]", "[PASS]", "[FAIL]", "repetition ", "RESULT")
        return [
            line.split(" — ")[0]
            for line in report.splitlines()
            if line.strip().startswith(keep) or line.startswith(keep)
        ]

    assert verdict_lines(report_1) == verdict_lines(report_4)


async def test_side_by_side_clocks_stay_their_own_and_the_real_one_comes_back() -> None:
    from concierge.tools import capabilities

    real = capabilities.datetime
    first = datetime(2026, 7, 17, 12, 0, tzinfo=UTC)
    second = datetime(2026, 12, 1, 9, 0, tzinfo=UTC)
    seen: dict[str, list[datetime]] = {"a": [], "b": []}

    async def read(name: str, now: datetime, pause: float) -> None:
        with pinned_clock(now):
            for _ in range(3):
                seen[name].append(capabilities.datetime.now(UTC))
                await asyncio.sleep(pause)

    # "a" closes its block while "b" still runs: "b" keeps its clock, and only the last block
    # to close puts the real one back.
    await asyncio.gather(read("a", first, 0.001), read("b", second, 0.004))

    assert seen["a"] == [first] * 3
    assert seen["b"] == [second] * 3
    assert capabilities.datetime is real
    assert run_module._pinned_blocks == 0


@pytest.mark.parametrize(
    ("argv", "error"),
    [
        (["--concurrency", "0"], "--concurrency must be 1 or more"),
        (["--concurrency", "2", "--backend", "real"], "stub backend only"),
    ],
)
def test_concurrency_is_refused_where_it_cannot_hold(
    argv: list[str], error: str, capsys: pytest.CaptureFixture[str]
) -> None:
    assert main(["-k", "1", *argv]) == 2
    assert error in capsys.readouterr().err
