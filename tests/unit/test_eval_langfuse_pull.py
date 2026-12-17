"""``concierge.evals.langfuse_pull`` — paging, grouping, missing fields, error levels, timeline.

No network, ever: every HTTP call goes through an ``httpx.MockTransport`` that answers like
``GET /api/public/v2/observations``. Fixtures are tiny synthetic rows built in-test.
"""

from __future__ import annotations

import json
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any

import httpx
import pytest

from concierge.evals import langfuse_pull
from concierge.evals.langfuse_pull import (
    LangfuseApiError,
    LangfuseClient,
    LangfuseConfig,
    LangfuseConfigError,
    OutputDirError,
    check_output_dir,
    format_session_timeline,
    group_by_trace,
    langfuse_main,
    normalize_observation,
    parse_since,
    summarize_traces,
)
from concierge.evals.run import main as evals_main

FAKE_ENV = {
    "LANGFUSE_PUBLIC_KEY": "pk-lf-FAKE-public-value",
    "LANGFUSE_SECRET_KEY": "sk-lf-FAKE-secret-value",
    "LANGFUSE_BASE_URL": "https://fake.langfuse.local",
}
NOW = datetime(2026, 12, 14, 12, 0, 0, tzinfo=UTC)
SESSION = "user-1:call-42"


def _obs(
    obs_id: str,
    trace_id: str | None,
    *,
    parent_id: str | None = None,
    is_root: bool = False,
    obs_type: str = "CHAIN",
    name: str | None = "LangGraph",
    start: str = "2026-12-14T10:00:00.000Z",
    end: str | None = "2026-12-14T10:00:01.000Z",
    latency: float | None = 1.0,
    level: str | None = "DEFAULT",
    status: str | None = "",
    session_id: str | None = "",
    user_id: str | None = "",
    tags: list[str] | None = None,
    model: str | None = "",
    usage: dict[str, int] | None = None,
    total_cost: float | None = None,
    inp: Any = "[REDACTED]",
    out: Any = "[REDACTED]",
) -> dict[str, Any]:
    """One raw v2 observation row, as Langfuse returns it (camelCase)."""
    return {
        "id": obs_id,
        "traceId": trace_id,
        "parentObservationId": parent_id,
        "isRootObservation": is_root,
        "type": obs_type,
        "name": name,
        "startTime": start,
        "endTime": end,
        "latency": latency,
        "level": level,
        "statusMessage": status,
        "sessionId": session_id,
        "userId": user_id,
        "tags": tags if tags is not None else [],
        "model": model,
        "usageDetails": usage if usage is not None else {},
        "totalCost": total_cost,
        "input": inp,
        "output": out,
    }


def _root(
    trace: str, clock: str, *, day: str = "2026-12-02", latency: float = 2.0, **kw: Any
) -> dict[str, Any]:
    """A trace's root ``LangGraph`` span: the one row that carries session, user and tags."""
    fields: dict[str, Any] = dict(
        is_root=True,
        name="LangGraph",
        start=f"{day}T{clock}.000Z",
        end=f"{day}T{clock}.900Z",
        latency=latency,
        session_id=SESSION,
        user_id="user-1",
        tags=["modality:voice"],
    )
    fields.update(kw)
    return _obs(f"{trace}-root", trace, **fields)


def _session_handler(
    rows: list[dict[str, Any]],
) -> tuple[httpx.MockTransport, list[dict[str, str]]]:
    """A transport that behaves like the real endpoint: ``sessionId`` matches root rows only."""
    calls: list[dict[str, str]] = []

    def handler(request: httpx.Request) -> httpx.Response:
        params = dict(request.url.params)
        calls.append(params)
        if params.get("sessionId") is not None:
            roots = [r for r in rows if r.get("sessionId") == params["sessionId"]]
            return httpx.Response(200, json={"data": roots, "meta": {}})
        if "filter" in params:
            wanted = set(json.loads(params["filter"])[0]["value"])
            return httpx.Response(
                200, json={"data": [r for r in rows if r.get("traceId") in wanted], "meta": {}}
            )
        return httpx.Response(200, json={"data": rows, "meta": {}})

    return httpx.MockTransport(handler), calls


def _turn(output: str, n: int) -> list[str]:
    """The header, step and outcome lines of turn ``n`` in a printed timeline."""
    lines = output.splitlines()
    start = next(i for i, line in enumerate(lines) if line.startswith(f"Turn {n}  "))
    end = next(
        (i for i in range(start + 1, len(lines)) if lines[i].startswith("Turn ")), len(lines)
    )
    return [line for line in lines[start:end] if line]


def _timeline(rows: list[dict[str, Any]], *, with_io: bool = False) -> str:
    return format_session_timeline(SESSION, group_by_trace(rows, with_io=with_io), with_io=with_io)


# --- configuration and argument parsing -----------------------------------------------------------


def test_config_from_env_and_secret_redaction() -> None:
    cfg = LangfuseConfig.from_env(FAKE_ENV)
    assert cfg.base_url == "https://fake.langfuse.local"
    rendered = repr(cfg)
    assert FAKE_ENV["LANGFUSE_PUBLIC_KEY"] not in rendered
    assert FAKE_ENV["LANGFUSE_SECRET_KEY"] not in rendered

    # LANGFUSE_HOST is the fallback name (the SDK's own variable).
    cfg_host = LangfuseConfig.from_env(
        {
            "LANGFUSE_PUBLIC_KEY": "pk",
            "LANGFUSE_SECRET_KEY": "sk",
            "LANGFUSE_HOST": "https://host.example/",
        }
    )
    assert cfg_host.base_url == "https://host.example"

    with pytest.raises(LangfuseConfigError, match="LANGFUSE_SECRET_KEY"):
        LangfuseConfig.from_env({"LANGFUSE_PUBLIC_KEY": "pk", "LANGFUSE_BASE_URL": "https://x"})
    with pytest.raises(LangfuseConfigError, match="LANGFUSE_BASE_URL"):
        LangfuseConfig.from_env({"LANGFUSE_PUBLIC_KEY": "pk", "LANGFUSE_SECRET_KEY": "sk"})


def test_parse_since_durations_and_iso() -> None:
    assert parse_since("7d", now=NOW) == NOW - timedelta(days=7)
    assert parse_since("24h", now=NOW) == NOW - timedelta(hours=24)
    assert parse_since("30m", now=NOW) == NOW - timedelta(minutes=30)
    assert parse_since("2w", now=NOW) == NOW - timedelta(weeks=2)
    assert parse_since("2026-12-01T00:00:00Z", now=NOW) == datetime(2026, 12, 1, tzinfo=UTC)
    for bad in ("0d", "-3d", "not-a-duration", "", "7x"):
        with pytest.raises(ValueError):
            parse_since(bad, now=NOW)


# --- pull: paging, grouping, privacy --------------------------------------------------------------


def test_pull_pages_groups_by_trace_and_drops_io(tmp_path: Path) -> None:
    """Follows ``meta.cursor`` (an empty page can carry one), groups rows by ``traceId``, writes one
    JSONL per trace plus ``summary.json``, and never asks for or writes ``io``/``metadata``."""
    pages = {
        None: {
            "data": [
                _root("trace-1", "10:00:00", day="2026-12-14", latency=1.2, session_id="sess-A"),
                _obs(
                    "o-t2-gen",
                    "trace-2",
                    parent_id="o-t2-agent",
                    obs_type="GENERATION",
                    name="ChatOpenAI",
                    start="2026-12-14T11:00:00.100Z",
                    end="2026-12-14T11:00:01.100Z",
                    latency=1.0,
                    model="deepseek-v4-pro",
                    usage={"input": 100, "input_cache_read": 500, "output": 20, "total": 620},
                ),
            ],
            "meta": {"cursor": "cur-page-2"},
        },
        "cur-page-2": {"data": [], "meta": {"cursor": "cur-page-3", "comment": "keep paging"}},
        "cur-page-3": {
            "data": [
                _obs(
                    "o-t1-agent",
                    "trace-1",
                    parent_id="trace-1-root",
                    obs_type="AGENT",
                    name="agent",
                    start="2026-12-14T10:00:00.050Z",
                    end="2026-12-14T10:00:01.150Z",
                    latency=1.1,
                ),
                _root(
                    "trace-2",
                    "11:00:00",
                    day="2026-12-14",
                    latency=2.0,
                    inp="caller words",
                    out="reply text",
                ),
            ],
            "meta": {},
        },
    }
    requests: list[httpx.Request] = []

    def handler(request: httpx.Request) -> httpx.Response:
        requests.append(request)
        assert request.method == "GET"
        assert request.url.path == "/api/public/v2/observations"
        assert request.headers["authorization"].startswith("Basic ")
        return httpx.Response(200, json=pages[request.url.params.get("cursor")])

    out_dir = tmp_path / "pull-out"
    rc = langfuse_main(
        ["pull", "--since", "7d", "--out", str(out_dir)],
        environ=FAKE_ENV,
        transport=httpx.MockTransport(handler),
        now=NOW,
    )
    assert rc == 0
    assert [r.url.params.get("cursor") for r in requests] == [None, "cur-page-2", "cur-page-3"]
    first = requests[0].url.params
    assert first["fromStartTime"] == "2026-12-07T12:00:00Z"
    assert first["toStartTime"] == "2026-12-14T12:00:00Z"
    assert first["limit"] == "1000"
    fields = first["fields"].split(",")
    assert "io" not in fields and "metadata" not in fields
    assert {"core", "basic", "usage", "model", "metrics", "trace_context"} <= set(fields)

    traces_dir = out_dir / "traces"
    assert sorted(p.name for p in traces_dir.iterdir()) == ["trace-1.jsonl", "trace-2.jsonl"]
    trace1_text = (traces_dir / "trace-1.jsonl").read_text(encoding="utf-8")
    trace2_text = (traces_dir / "trace-2.jsonl").read_text(encoding="utf-8")
    records = [json.loads(line) for line in (trace1_text + trace2_text).splitlines()]
    assert [r["id"] for r in records if r["trace_id"] == "trace-1"] == [
        "trace-1-root",  # 10:00:00.000
        "o-t1-agent",  # 10:00:00.050
    ]
    assert "caller words" not in trace2_text and "reply text" not in trace2_text
    for record in records:
        assert "input" not in record and "output" not in record and "metadata" not in record

    summary = json.loads((out_dir / "summary.json").read_text(encoding="utf-8"))
    assert summary["window"] == {"from": "2026-12-07T12:00:00Z", "to": "2026-12-14T12:00:00Z"}
    assert (summary["traces"], summary["sessions"], summary["observations"]) == (2, 2, 4)
    assert summary["traces_without_session"] == 0
    assert summary["by_name"]["LangGraph"] == {
        "count": 2,
        "types": ["CHAIN"],
        "errors": 0,
        "warnings": 0,
        "latency_count": 2,
        "latency_p50_s": 1.6,
        "latency_p90_s": 1.92,
        "ttft_count": 0,
        "ttft_p50_s": None,
        "ttft_p90_s": None,
    }
    assert summary["usage"] == {
        "generations": 1,
        "models": {"deepseek-v4-pro": 1},
        "input_tokens": 100,
        "cached_input_tokens": 500,
        "output_tokens": 20,
        "total_tokens": 620,
        "total_cost_usd": None,
        "costed_generations": 0,
        "uncosted_generations": 1,
    }
    assert summary["sessions_detail"] == [
        {
            "session_id": "sess-A",
            "user_id": "user-1",
            "traces": 1,
            "start_time": "2026-12-14T10:00:00.000Z",
            "end_time": "2026-12-14T10:00:01.150Z",  # the latest span's end, not the root's
            "tags": ["modality:voice"],
            "tools": [],
            "hold_tools": [],
            "has_confirm": False,
            "error_traces": 0,
            "trace_ids": ["trace-1"],
        },
        {
            "session_id": SESSION,
            "user_id": "user-1",
            "traces": 1,
            "start_time": "2026-12-14T11:00:00.000Z",
            "end_time": "2026-12-14T11:00:01.100Z",
            "tags": ["modality:voice"],
            "tools": [],
            "hold_tools": [],
            "has_confirm": False,
            "error_traces": 0,
            "trace_ids": ["trace-2"],
        },
    ]


def test_pull_refuses_a_directory_that_already_holds_traces(tmp_path: Path) -> None:
    out_dir = tmp_path / "out"
    (out_dir / "traces").mkdir(parents=True)
    (out_dir / "traces" / "old.jsonl").write_text("{}\n", encoding="utf-8")
    requested: list[httpx.Request] = []

    def handler(request: httpx.Request) -> httpx.Response:
        requested.append(request)
        return httpx.Response(200, json={"data": [], "meta": {}})

    rc = langfuse_main(
        ["pull", "--since", "7d", "--out", str(out_dir)],
        environ=FAKE_ENV,
        transport=httpx.MockTransport(handler),
        now=NOW,
    )
    assert rc == 2  # refused before any request is made
    assert requested == []
    assert (out_dir / "traces" / "old.jsonl").read_text() == "{}\n"
    with pytest.raises(OutputDirError, match="new or empty --out"):
        check_output_dir(out_dir)
    check_output_dir(tmp_path / "fresh")  # not created yet: fine
    (tmp_path / "empty-traces" / "traces").mkdir(parents=True)
    check_output_dir(tmp_path / "empty-traces")  # there, but empty: fine


def test_pull_with_io_requests_and_writes_io(tmp_path: Path) -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        fields = request.url.params["fields"].split(",")
        assert "io" in fields and "metadata" not in fields
        return httpx.Response(
            200,
            json={
                "data": [_root("trace-io", "11:00:00", inp="hello", out="world")],
                "meta": {},
            },
        )

    out_dir = tmp_path / "io-out"
    rc = langfuse_main(
        ["pull", "--since", "1d", "--with-io", "--out", str(out_dir)],
        environ=FAKE_ENV,
        transport=httpx.MockTransport(handler),
        now=NOW,
    )
    assert rc == 0
    record = json.loads((out_dir / "traces" / "trace-io.jsonl").read_text().strip())
    assert (record["input"], record["output"]) == ("hello", "world")
    assert json.loads((out_dir / "summary.json").read_text())["with_io"] is True


# --- normalisation: missing fields, error levels ---------------------------------------------------


def test_missing_fields_and_error_levels() -> None:
    """A row missing any field normalises without raising; latency falls back to the timestamps;
    ERROR/WARNING are counted per observation, per name and per trace."""
    sparse_rows: list[dict[str, Any]] = [
        # No name, level, latency, model, usage, tags or session: latency from start/end.
        {
            "id": "obs-sparse",
            "traceId": "trace-sparse",
            "startTime": "2026-12-14T10:00:00.000Z",
            "endTime": "2026-12-14T10:00:00.250Z",
            "type": "SPAN",
        },
        # No endTime, latency or traceId at all.
        {
            "id": "obs-notrace",
            "type": "TOOL",
            "name": "hold_create_booking",
            "level": "ERROR",
            "statusMessage": "[REDACTED]",
            "startTime": "2026-12-14T10:00:01.000Z",
        },
        # Lower-case level, legacy flat usage, a cost, a time to first token.
        {
            "id": "obs-gen-err",
            "traceId": "trace-err",
            "type": "GENERATION",
            "name": "ChatOpenAI",
            "level": "error",
            "startTime": "2026-12-14T10:01:00.000Z",
            "endTime": "2026-12-14T10:01:00.800Z",
            "latency": 0.8,
            "model": "deepseek-v4-pro",
            "timeToFirstToken": 0.5,
            "inputUsage": 42,
            "totalUsage": 42,
            "totalCost": 0.0012,
        },
        {
            "id": "obs-warn",
            "traceId": "trace-err",
            "type": "CHAIN",
            "name": "gate",
            "level": "WARNING",
            "startTime": "2026-12-14T10:01:00.900Z",
            "latency": 0.05,
        },
    ]

    sparse = normalize_observation(sparse_rows[0])
    assert sparse["latency_seconds"] == pytest.approx(0.25)
    assert (sparse["level"], sparse["name"], sparse["session_id"]) == ("DEFAULT", None, None)
    assert normalize_observation(sparse_rows[1])["latency_seconds"] is None
    assert "input" not in sparse

    grouped = group_by_trace(sparse_rows)
    assert list(grouped) == ["trace-sparse", "_unknown_trace", "trace-err"]  # by first start time
    summary = summarize_traces(grouped)
    assert (summary["traces"], summary["observations"]) == (3, 4)
    assert (summary["traces_without_session"], summary["sessions"]) == (3, 0)
    assert summary["by_level"] == {"DEFAULT": 1, "ERROR": 2, "WARNING": 1}
    assert summary["error_counts"] == {
        "observations": 2,
        "traces": 2,
        "by_name": {"ChatOpenAI": 1, "hold_create_booking": 1},
    }
    unnamed = summary["by_name"]["(unnamed)"]
    assert (unnamed["latency_p50_s"], unnamed["latency_p90_s"]) == (0.25, 0.25)
    hold = summary["by_name"]["hold_create_booking"]
    assert (hold["errors"], hold["latency_p50_s"], hold["latency_count"]) == (1, None, 0)
    assert summary["by_name"]["gate"]["warnings"] == 1
    gen = summary["by_name"]["ChatOpenAI"]
    assert (gen["errors"], gen["ttft_count"], gen["ttft_p50_s"]) == (1, 1, 0.5)
    assert summary["usage"]["input_tokens"] == 42
    assert summary["usage"]["total_cost_usd"] == pytest.approx(0.0012)
    assert (summary["usage"]["costed_generations"], summary["usage"]["uncosted_generations"]) == (
        1,
        0,
    )


def test_api_errors_and_repeated_cursor_abort() -> None:
    cfg = LangfuseConfig.from_env(FAKE_ENV)
    window = {"from_start_time": NOW - timedelta(days=1), "to_start_time": NOW}

    def gone(request: httpx.Request) -> httpx.Response:
        return httpx.Response(410, json={"error": "LANGFUSE_V3_API_REMOVED"})

    with LangfuseClient(cfg, transport=httpx.MockTransport(gone)) as client:
        with pytest.raises(LangfuseApiError, match="HTTP 410") as raised:
            client.iter_observations(**window)
    assert FAKE_ENV["LANGFUSE_PUBLIC_KEY"] not in str(raised.value)

    def stuck(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, json={"data": [], "meta": {"cursor": "same-cursor"}})

    with LangfuseClient(cfg, transport=httpx.MockTransport(stuck)) as client:
        with pytest.raises(LangfuseApiError, match="repeated cursor"):
            client.iter_observations(**window)


def test_rate_limit_is_waited_out_and_secrets_are_scrubbed(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """HTTP 429 is retried after the wait the response names (else a fallback, capped); a body that
    echoes a key never reaches the error message."""
    slept: list[float] = []
    monkeypatch.setattr(langfuse_pull, "_sleep", slept.append)
    cfg = LangfuseConfig.from_env(FAKE_ENV)
    window = {"from_start_time": NOW - timedelta(days=1), "to_start_time": NOW}

    answers = iter(
        [
            (429, {"message": "Too many requests", "details": {"retryAfterSeconds": 7}}),
            (429, {"message": "Too many requests"}),  # no wait named: the fallback
            (200, {"data": [_root("trace-1", "10:00:00")], "meta": {}}),
        ]
    )

    def handler(request: httpx.Request) -> httpx.Response:
        status, body = next(answers)
        return httpx.Response(status, json=body)

    with LangfuseClient(cfg, transport=httpx.MockTransport(handler)) as client:
        rows = client.iter_observations(**window)
    assert [r["id"] for r in rows] == ["trace-1-root"] and slept == [7.0, 15.0]

    slept.clear()
    always = httpx.MockTransport(
        lambda r: httpx.Response(
            429, json={"message": "slow down", "details": {"retryAfterSeconds": 999}}
        )
    )
    with LangfuseClient(cfg, transport=always) as client:
        with pytest.raises(LangfuseApiError, match="kept rate-limiting.*after 5 waits"):
            client.iter_observations(**window)
    assert slept == [60.0] * 5  # capped

    echoing = httpx.MockTransport(
        lambda r: httpx.Response(
            401,
            json={"message": f"rejected {FAKE_ENV['LANGFUSE_SECRET_KEY']} and {cfg.public_key}"},
        )
    )
    with LangfuseClient(cfg, transport=echoing) as client:
        with pytest.raises(LangfuseApiError, match="HTTP 401") as raised:
            client.iter_observations(**window)
    message = str(raised.value)
    assert "rejected [redacted] and [redacted]" in message
    assert FAKE_ENV["LANGFUSE_SECRET_KEY"] not in message
    assert FAKE_ENV["LANGFUSE_PUBLIC_KEY"] not in message


# --- session: two-step expansion and the timeline -------------------------------------------------


def _booking_session_rows() -> list[dict[str, Any]]:
    """Three turns of a voice call that ends in a hold, shaped like the real traces."""
    return [
        _root("trace-1", "11:24:11", latency=2.0),
        _obs("t1-trim", "trace-1", parent_id="trace-1-root", name="trim", latency=0.001),
        _obs(
            "t1-agent",
            "trace-1",
            parent_id="trace-1-root",
            obs_type="AGENT",
            name="agent",
            start="2026-12-02T11:24:11.020Z",
            latency=1.2,
        ),
        _obs(
            "t1-gen",
            "trace-1",
            parent_id="t1-agent",
            obs_type="GENERATION",
            name="ChatOpenAI",
            start="2026-12-02T11:24:11.025Z",
            latency=1.18,
            model="deepseek-v4-flash",
            usage={"input": 200, "input_cache_read": 16000, "output": 50, "total": 16250},
        ),
        _obs(
            "t1-gate",
            "trace-1",
            parent_id="trace-1-root",
            name="gate",
            start="2026-12-02T11:24:12.230Z",
            latency=0.15,
        ),
        _obs(
            "t1-tool",
            "trace-1",
            parent_id="t1-gate",
            obs_type="TOOL",
            name="hold_create_booking",
            start="2026-12-02T11:24:12.235Z",
            latency=0.14,
        ),
        _obs(
            "t1-confirm",
            "trace-1",
            parent_id="trace-1-root",
            name="confirm",
            start="2026-12-02T11:24:12.400Z",
            latency=0.001,
            status="[REDACTED]",
            out=None,
        ),
        # Turn 2: the caller's unclear answer; a side reply; the gate re-asked.
        _root("trace-2", "11:24:20", latency=1.0),
        _obs(
            "t2-confirm",
            "trace-2",
            parent_id="trace-2-root",
            name="confirm",
            start="2026-12-02T11:24:20.010Z",
            latency=0.95,
            status="[REDACTED]",
            out=None,
        ),
        _obs(
            "t2-side-gen",
            "trace-2",
            parent_id="t2-confirm",
            obs_type="GENERATION",
            name="ChatOpenAI",
            start="2026-12-02T11:24:20.020Z",
            latency=0.9,
            model="deepseek-v4-flash",
            usage={"input": 100, "input_cache_read": 16200, "output": 20, "total": 16320},
        ),
        # Turn 3: the caller's answer resolves the gate; the agent replies.
        _root("trace-3", "11:24:30", latency=1.2),
        _obs(
            "t3-confirm",
            "trace-3",
            parent_id="trace-3-root",
            name="confirm",
            start="2026-12-02T11:24:30.010Z",
            latency=0.131,
        ),
        _obs(
            "t3-route-confirm",
            "trace-3",
            parent_id="t3-confirm",
            name="route_confirm",
            start="2026-12-02T11:24:30.140Z",
            latency=0.001,
        ),
        _obs(
            "t3-agent",
            "trace-3",
            parent_id="trace-3-root",
            obs_type="AGENT",
            name="agent",
            start="2026-12-02T11:24:30.150Z",
            latency=1.0,
        ),
        _obs(
            "t3-gen",
            "trace-3",
            parent_id="t3-agent",
            obs_type="GENERATION",
            name="ChatOpenAI",
            start="2026-12-02T11:24:30.155Z",
            latency=0.99,
            model="deepseek-v4-flash",
            usage={"input": 150, "input_cache_read": 16300, "output": 25, "total": 16475},
        ),
    ]


RESOLVED = "resolved (commit / release / redirect; which one is not in the trace)"
ASKED = "paused: interrupt raised (gate asked, waiting for the caller)"


def test_session_expands_root_only_session_rows_then_prints_the_timeline(
    capsys: pytest.CaptureFixture[str],
) -> None:
    transport, calls = _session_handler(_booking_session_rows())
    # Through the documented command: `python -m concierge.evals langfuse session <id>`.
    rc = evals_main(
        ["langfuse", "session", SESSION, "--since", "30d"],
        environ=FAKE_ENV,
        transport=transport,
    )
    assert rc == 0

    # Step 1 finds the session's traces from the root rows alone (child spans carry no sessionId);
    # step 2 fetches every span of those traces by id. Both are read-only GETs inside a time window.
    assert len(calls) == 2
    assert calls[0]["sessionId"] == SESSION
    assert json.loads(calls[1]["filter"]) == [
        {
            "type": "stringOptions",
            "column": "traceId",
            "operator": "any of",
            "value": ["trace-1", "trace-2", "trace-3"],
        }
    ]
    assert "sessionId" not in calls[1]
    for call in calls:
        assert call["fromStartTime"] < call["toStartTime"]
        assert "io" not in call["fields"].split(",")

    out = capsys.readouterr().out
    lines = out.splitlines()
    assert lines[0] == f"Session: {SESSION}"
    assert "User: user-1 | Tags: modality:voice | Turns: 3 | Models: deepseek-v4-flash" in out
    assert "Cost: unreported (3/3 generations null/0)" in out
    assert "[REDACTED]" not in out  # no io, so nothing masked is echoed

    turn1 = _turn(out, 1)
    assert (
        turn1[0]
        == "Turn 1  [11:24:11.000]  caller turn  trace=trace-1  total=2.000s [modality:voice]"
    )
    assert turn1[1:] == [
        "  -> agent #1 [deepseek-v4-flash] 1.180s (in=200, cached=16000, out=50)",
        "  -> gate 0.150s: hold_create_booking(0.140s)",
        f"  -> confirm 0.001s: {ASKED}",
        "  => outcome: hold proposed (hold_create_booking) -> gate asked, "
        "waiting for the caller's answer",
    ]

    turn2 = _turn(out, 2)
    assert (
        turn2[0]
        == "Turn 2  [11:24:20.000]  confirm resume  trace=trace-2  total=1.000s [modality:voice]"
    )
    assert turn2[1:] == [
        "  -> confirm 0.950s: paused: interrupt raised (re-asked after a side reply)",
        "       model call inside confirm [deepseek-v4-flash] 0.900s (in=100, cached=16200, out=20)",
        "  => outcome: gate still open: re-asked, waiting for the caller's answer",
    ]

    turn3 = _turn(out, 3)
    assert (
        turn3[0]
        == "Turn 3  [11:24:30.000]  confirm resume  trace=trace-3  total=1.200s [modality:voice]"
    )
    assert turn3[1:] == [
        f"  -> confirm 0.131s: {RESOLVED}",
        "  -> agent #1 [deepseek-v4-flash] 0.990s (in=150, cached=16300, out=25)",
        "  => outcome: gate resolved (0.131s) -> agent replied. "
        "NOT in the trace: committed or released",
    ]


def test_session_expansion_batches_trace_ids(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """A long session (an eval run shares one session id across every repetition) asks for its
    traces in batches, so the request stays inside URL length limits."""
    rows = _booking_session_rows() + [_root(f"trace-{n}", "11:25:00") for n in range(4, 8)]
    transport, calls = _session_handler(rows)
    monkeypatch.setattr(langfuse_pull, "TRACE_BATCH_SIZE", 3)
    rc = langfuse_main(
        ["session", SESSION, "--since", "30d"],
        environ=FAKE_ENV,
        transport=transport,
        now=NOW,
    )
    assert rc == 0
    batches = [json.loads(c["filter"])[0]["value"] for c in calls if "filter" in c]
    assert [len(b) for b in batches] == [3, 3, 1]
    assert sorted(t for b in batches for t in b) == sorted({r["traceId"] for r in rows})
    assert "Turns: 7" in capsys.readouterr().out


def test_session_pull_then_offline_timeline(tmp_path: Path, capsys: pytest.CaptureFixture[str]):
    """``pull --session`` writes one session's traces; ``session --from-dir`` reads them back with
    no network and no credentials, and strips io unless it is asked for again."""

    def never(request: httpx.Request) -> httpx.Response:
        raise AssertionError("an offline session must not call Langfuse")

    offline = httpx.MockTransport(never)
    transport, _ = _session_handler(_booking_session_rows())
    pull_dir = tmp_path / "sess-pull"
    assert (
        langfuse_main(
            ["pull", "--since", "30d", "--session", SESSION, "--out", str(pull_dir)],
            environ=FAKE_ENV,
            transport=transport,
            now=NOW,
        )
        == 0
    )
    assert sorted(p.name for p in (pull_dir / "traces").iterdir()) == [
        "trace-1.jsonl",
        "trace-2.jsonl",
        "trace-3.jsonl",
    ]
    summary = json.loads((pull_dir / "summary.json").read_text())
    assert (summary["session_filter"], summary["traces"], summary["sessions"]) == (SESSION, 3, 1)
    assert summary["sessions_detail"][0]["hold_tools"] == ["hold_create_booking"]
    assert summary["sessions_detail"][0]["has_confirm"] is True

    assert langfuse_main(["session", SESSION, "--from-dir", str(pull_dir)], environ={}) == 0
    assert "  => outcome: gate resolved (0.131s) -> agent replied." in capsys.readouterr().out

    # A directory pulled with io: another session's traces stay out, and io is stripped unless
    # --with-io is passed to the reader as well.
    io_dir = tmp_path / "io-pull"
    io_rows = [dict(r, input="caller words", output="reply text") for r in _booking_session_rows()]
    io_rows += [_root("other", "11:30:00", session_id="someone:else", inp="x", out="y")]
    transport_io, _ = _session_handler(io_rows)
    assert (
        langfuse_main(
            ["pull", "--since", "30d", "--with-io", "--out", str(io_dir)],
            environ=FAKE_ENV,
            transport=transport_io,
            now=NOW,
        )
        == 0
    )
    assert langfuse_main(["session", SESSION, "--from-dir", str(io_dir)], transport=offline) == 0
    plain = capsys.readouterr().out
    assert "Turns: 3" in plain and "caller words" not in plain
    assert (
        langfuse_main(
            ["session", SESSION, "--from-dir", str(io_dir), "--with-io"], transport=offline
        )
        == 0
    )
    shown = capsys.readouterr().out
    assert (
        "Turns: 3" in shown
        and "  input:  caller words" in shown
        and "  output: reply text" in shown
    )


def test_cli_exit_codes(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    requested: list[httpx.Request] = []

    def handler(request: httpx.Request) -> httpx.Response:
        requested.append(request)
        return httpx.Response(200, json={"data": [], "meta": {}})

    empty = httpx.MockTransport(handler)

    # 2: no credentials (named, never their values), before any request.
    rc = langfuse_main(["pull", "--since", "7d", "--out", str(tmp_path / "a")], environ={})
    assert rc == 2 and requested == []
    assert "LANGFUSE_PUBLIC_KEY" in capsys.readouterr().err

    # 2: a window that ends before it starts.
    rc = langfuse_main(
        [
            "pull",
            "--since",
            "2026-12-10T00:00:00Z",
            "--until",
            "2026-12-01T00:00:00Z",
            "--out",
            str(tmp_path / "b"),
        ],
        environ=FAKE_ENV,
        transport=empty,
    )
    assert rc == 2 and requested == []
    assert "earlier than --until" in capsys.readouterr().err

    # 1: the API refused.
    refused = httpx.MockTransport(lambda r: httpx.Response(401, json={"message": "Unauthorized"}))
    rc = langfuse_main(
        ["pull", "--since", "7d", "--out", str(tmp_path / "c")],
        environ=FAKE_ENV,
        transport=refused,
        now=NOW,
    )
    assert rc == 1
    assert "HTTP 401" in capsys.readouterr().err

    # 1: a session with no traces in the window, with a hint to widen it.
    rc = langfuse_main(["session", "no-such-session"], environ=FAKE_ENV, transport=empty, now=NOW)
    assert rc == 1
    assert "no traces found in --since 30d; widen --since" in capsys.readouterr().err
    assert "no traces found" in format_session_timeline("empty", {})

    # 2: an empty session id would filter nothing and pass the whole window off as one session.
    for argv in (
        ["session", ""],
        ["session", "  "],
        ["pull", "--session", "", "--since", "7d", "--out", str(tmp_path / "e")],
    ):
        before = len(requested)
        rc = langfuse_main(argv, environ=FAKE_ENV, transport=empty, now=NOW)
        assert rc == 2 and len(requested) == before
        assert "session id must not be empty" in capsys.readouterr().err

    # 2: --from-dir that holds no traces.
    rc = langfuse_main(["session", "x", "--from-dir", str(tmp_path / "missing")], environ={})
    assert rc == 2
    assert "trace directory not found" in capsys.readouterr().err

    # 2: argparse's own usage error: no subcommand, a missing required flag, an unknown flag.
    for argv in ([], ["pull"], ["session"], ["session", "s", "--bogus"]):
        with pytest.raises(SystemExit) as exited:
            langfuse_main(argv, environ={})
        assert exited.value.code == 2


# --- timeline: the other shapes a real trace takes ------------------------------------------------


def test_timeline_error_turn_and_failed_hold() -> None:
    """A model call that raised (2026-12-13/14) and a hold the gate refused (2026-12-02): both are
    ERROR level with a masked status message, on the span and on its parents."""
    out = _timeline(
        [
            _root("trace-err", "10:19:12", latency=0.9, level="ERROR", status="[REDACTED]"),
            _obs("e-trim", "trace-err", parent_id="trace-err-root", name="trim", latency=0.001),
            _obs(
                "e-agent",
                "trace-err",
                parent_id="trace-err-root",
                obs_type="AGENT",
                name="agent",
                latency=0.893,
                level="ERROR",
                status="[REDACTED]",
            ),
            _obs(
                "e-gen",
                "trace-err",
                parent_id="e-agent",
                obs_type="GENERATION",
                name="ChatOpenAI",
                latency=0.887,
                level="ERROR",
                status="[REDACTED]",
                model="deepseek-v4-pro",
                out=None,
            ),
            _root("trace-hold", "10:20:12", latency=1.5, level="ERROR", status="[REDACTED]"),
            _obs(
                "h-agent",
                "trace-hold",
                parent_id="trace-hold-root",
                obs_type="AGENT",
                name="agent",
                start="2026-12-02T10:20:12.050Z",
                latency=1.0,
            ),
            _obs(
                "h-gate",
                "trace-hold",
                parent_id="trace-hold-root",
                name="gate",
                start="2026-12-02T10:20:13.060Z",
                latency=0.15,
                level="ERROR",
                status="[REDACTED]",
            ),
            _obs(
                "h-tool",
                "trace-hold",
                parent_id="h-gate",
                obs_type="TOOL",
                name="hold_create_booking",
                start="2026-12-02T10:20:13.061Z",
                latency=0.149,
                level="ERROR",
                status="[REDACTED]",
            ),
        ]
    )
    assert "Errors: 6 obs / 2 turn(s)" in out
    assert _turn(out, 1) == [
        "Turn 1  [10:19:12.000]  caller turn  trace=trace-err  total=0.900s [modality:voice] [ERROR]",
        "  -> agent #1 [deepseek-v4-pro] 0.887s (no usage) ERROR([REDACTED])",
        "  => outcome: ERROR (agent, ChatOpenAI)",
    ]
    assert _turn(out, 2) == [
        "Turn 2  [10:20:12.000]  caller turn  trace=trace-hold  total=1.500s [modality:voice] [ERROR]",
        "  -> agent #1 1.000s",
        "  -> gate 0.150s: hold_create_booking(0.149s, ERROR)",
        "  => outcome: ERROR (gate, hold_create_booking)",
    ]


def test_timeline_resolved_then_a_new_hold_in_the_same_turn() -> None:
    """A resume that answers one hold and, in the same graph run, proposes the next (the real shape
    of 2026-12-02 04:15, ``hold_reschedule_booking``): the turn ends with the gate open again."""
    out = _timeline(
        [
            _root("trace-g", "04:15:13", latency=1.3),
            _obs(
                "g-confirm",
                "trace-g",
                parent_id="trace-g-root",
                name="confirm",
                start="2026-12-02T04:15:13.796Z",
                latency=0.017,
            ),
            _obs(
                "g-route-confirm",
                "trace-g",
                parent_id="g-confirm",
                name="route_confirm",
                latency=0.001,
            ),
            _obs(
                "g-agent",
                "trace-g",
                parent_id="trace-g-root",
                obs_type="AGENT",
                name="agent",
                start="2026-12-02T04:15:13.811Z",
                latency=1.05,
            ),
            _obs(
                "g-gate",
                "trace-g",
                parent_id="trace-g-root",
                name="gate",
                start="2026-12-02T04:15:14.874Z",
                latency=0.2,
            ),
            _obs(
                "g-tool",
                "trace-g",
                parent_id="g-gate",
                obs_type="TOOL",
                name="hold_reschedule_booking",
                start="2026-12-02T04:15:14.876Z",
                latency=0.2,
            ),
            _obs(
                "g-confirm-2",
                "trace-g",
                parent_id="trace-g-root",
                name="confirm",
                start="2026-12-02T04:15:15.083Z",
                latency=0.001,
                status="[REDACTED]",
                out=None,
            ),
        ]
    )
    assert _turn(out, 1) == [
        "Turn 1  [04:15:13.000]  confirm resume  trace=trace-g  total=1.300s [modality:voice]",
        f"  -> confirm 0.017s: {RESOLVED}",
        "  -> agent #1 1.050s",
        "  -> gate 0.200s: hold_reschedule_booking(0.200s)",
        f"  -> confirm 0.001s: {ASKED}",
        "  => outcome: hold proposed (hold_reschedule_booking) -> gate asked, "
        "waiting for the caller's answer",
    ]


def test_timeline_fixed_reply_turn_and_io_previews() -> None:
    """A confirm that ends the turn with no model call (``route_confirm`` -> END), a bare turn with
    no agent span at all, and the ``--with-io`` previews."""
    rows = [
        _root("trace-f", "05:09:14", latency=0.032, inp="caller words", out="fixed reply"),
        _obs("f-confirm", "trace-f", parent_id="trace-f-root", name="confirm", latency=0.024),
        _obs(
            "f-route-confirm", "trace-f", parent_id="f-confirm", name="route_confirm", latency=0.001
        ),
        _root("trace-bare", "05:09:40", latency=0.01),
    ]
    out = _timeline(rows)
    assert _turn(out, 1) == [
        "Turn 1  [05:09:14.000]  confirm resume  trace=trace-f  total=0.032s [modality:voice]",
        f"  -> confirm 0.024s: {RESOLVED}",
        "  => outcome: gate resolved (0.024s) -> fixed reply. NOT in the trace: committed or released",
    ]
    assert _turn(out, 2)[-1] == "  => outcome: completed (no agent/tool spans recorded)"
    assert "caller words" not in out

    with_io = _timeline(rows, with_io=True)
    assert "  input:  caller words" in with_io and "  output: fixed reply" in with_io
