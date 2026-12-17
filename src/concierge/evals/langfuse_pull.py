"""Read-only Langfuse v2 observations puller and session timeline renderer.

Langfuse Cloud removed the v1 list endpoints (``/api/public/traces``, ``/api/public/observations``,
``/api/public/sessions``) on 2026-11-16. This module reads exclusively from
``GET /api/public/v2/observations`` with cursor pagination, groups observation rows by ``traceId``,
writes one JSONL file per trace plus a summary, and renders a single session as a chronological
turn-by-turn timeline.

Key operational details observed on ``squoot-dev`` (the deployed dev project):

- One trace is one caller turn. Its root is the ``LangGraph`` span; under it sit ``trim``,
  ``agent`` (one per model pass, with a ``ChatOpenAI`` generation inside), ``route``, ``gate`` (with
  one ``TOOL`` span per tool call), ``route_gate``, ``confirm`` and ``route_confirm``.
- ``sessionId`` (``<user_id>:<thread_id>``), ``userId``, ``tags`` (``modality:voice``…) and
  ``traceName`` are stamped only on that root; child spans carry empty strings. A ``sessionId``
  filter therefore returns root rows only, so a session is read in two steps: find its ``traceId``s
  by ``sessionId``, then fetch every observation of those traces through the ``filter`` parameter.
- ``input``, ``output`` and ``statusMessage`` are ``[REDACTED]`` on export by the service's masking
  hook (``observability/masking.py``), and so is the LangGraph bookkeeping stored under
  ``metadata``. The ``metadata`` group is never requested here.
- A paused ``confirm`` is the interrupt: its span has a status message and nothing follows it. The
  commit or release a later answer triggers runs inside the ``confirm`` node as a capability call,
  not a tool, so it has no span: a booking that committed and one that was released look the same.
- ``input`` and ``output`` are neither requested nor written unless ``--with-io`` is passed.
- Credentials come strictly from environment variables (``LANGFUSE_PUBLIC_KEY``,
  ``LANGFUSE_SECRET_KEY``, ``LANGFUSE_BASE_URL`` or ``LANGFUSE_HOST``) and are never printed,
  logged, or serialized.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import sys
import time
from collections import Counter, defaultdict
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any, TypeGuard

import httpx

from concierge.evals.metrics import percentile

#: Default v2 field groups requested when ``--with-io`` is off (no ``io`` or ``metadata``).
DEFAULT_FIELDS = "core,basic,time,model,usage,metrics,trace_context"
#: Field groups requested when ``--with-io`` is passed.
FIELDS_WITH_IO = f"{DEFAULT_FIELDS},io"

#: Maximum rows per page supported by Langfuse ``GET /api/public/v2/observations``.
MAX_PAGE_LIMIT = 1000
#: Number of ``traceId``s per batched ``filter`` query when expanding a session.
TRACE_BATCH_SIZE = 50
#: Padding added around the requested window when fetching all spans of known ``traceId``s.
_TRACE_WINDOW_PAD = timedelta(hours=1)
#: A rate-limited request (HTTP 429) is retried this many times, after the wait the response names
#: in ``details.retryAfterSeconds`` (else the fallback), never longer than the cap.
_RATE_LIMIT_RETRIES = 5
_RATE_LIMIT_FALLBACK_WAIT_S = 15.0
_RATE_LIMIT_MAX_WAIT_S = 60.0

_sleep = time.sleep

_DURATION_RE = re.compile(r"^(\d+)\s*([mhdw])$", re.IGNORECASE)
_SAFE_FILENAME_RE = re.compile(r"^[A-Za-z0-9._-]{1,120}$")


class LangfuseConfigError(ValueError):
    """Raised when required Langfuse environment variables are missing or malformed."""


class LangfuseApiError(RuntimeError):
    """Raised when the Langfuse API returns an error or an unexpected payload."""


class OutputDirError(ValueError):
    """Raised when the pull output directory already holds traces from an earlier pull."""


@dataclass(frozen=True)
class LangfuseConfig:
    """Read-only Langfuse connection settings loaded from the environment.

    ``repr`` intentionally omits the key values so credentials never leak into logs or tracebacks.
    """

    base_url: str
    public_key: str = field(repr=False)
    secret_key: str = field(repr=False)

    @classmethod
    def from_env(cls, environ: Mapping[str, str] | None = None) -> LangfuseConfig:
        env = os.environ if environ is None else environ
        public_key = (env.get("LANGFUSE_PUBLIC_KEY") or "").strip()
        secret_key = (env.get("LANGFUSE_SECRET_KEY") or "").strip()
        base_url = (env.get("LANGFUSE_BASE_URL") or env.get("LANGFUSE_HOST") or "").strip()
        missing: list[str] = []
        if not public_key:
            missing.append("LANGFUSE_PUBLIC_KEY")
        if not secret_key:
            missing.append("LANGFUSE_SECRET_KEY")
        if not base_url:
            missing.append("LANGFUSE_BASE_URL (or LANGFUSE_HOST)")
        if missing:
            raise LangfuseConfigError(
                f"missing required Langfuse environment variable(s): {', '.join(missing)}"
            )
        return cls(
            base_url=base_url.rstrip("/"),
            public_key=public_key,
            secret_key=secret_key,
        )


def parse_since(value: str, *, now: datetime | None = None) -> datetime:
    """Parse ``--since``: a relative duration (``30m``, ``24h``, ``7d``, ``2w``) or ISO datetime."""
    anchor = _ensure_utc(now or datetime.now(UTC))
    text = value.strip()
    if not text:
        raise ValueError("--since must not be empty")
    match = _DURATION_RE.fullmatch(text)
    if match:
        amount = int(match.group(1))
        if amount <= 0:
            raise ValueError(f"--since duration must be positive, got {value!r}")
        unit = match.group(2).lower()
        delta = {
            "m": timedelta(minutes=amount),
            "h": timedelta(hours=amount),
            "d": timedelta(days=amount),
            "w": timedelta(weeks=amount),
        }[unit]
        return anchor - delta
    try:
        return parse_iso_timestamp(text, flag="--since")
    except ValueError as exc:
        raise ValueError(
            f"invalid --since {value!r}: expected a duration (30m, 24h, 7d, 2w) or ISO 8601"
        ) from exc


def parse_iso_timestamp(value: str, *, flag: str = "timestamp") -> datetime:
    """Parse an ISO 8601 date-time string into a UTC-aware ``datetime``."""
    text = value.strip()
    if not text:
        raise ValueError(f"{flag} must not be empty")
    normalized = text[:-1] + "+00:00" if text.endswith(("Z", "z")) else text
    try:
        parsed = datetime.fromisoformat(normalized)
    except ValueError as exc:
        raise ValueError(f"invalid {flag} {value!r}: expected an ISO 8601 date-time") from exc
    return _ensure_utc(parsed)


def _ensure_utc(dt: datetime) -> datetime:
    if dt.tzinfo is None:
        return dt.replace(tzinfo=UTC)
    return dt.astimezone(UTC)


def format_iso_utc(dt: datetime) -> str:
    """Format a datetime as UTC ISO 8601 with ``Z`` suffix (e.g. ``2026-12-14T10:00:00Z``)."""
    utc = _ensure_utc(dt).replace(microsecond=0)
    return utc.isoformat().replace("+00:00", "Z")


def _try_parse_timestamp(value: Any) -> datetime | None:
    if not isinstance(value, str) or not value.strip():
        return None
    text = value.strip()
    if text.endswith(("Z", "z")):
        text = text[:-1] + "+00:00"
    try:
        return _ensure_utc(datetime.fromisoformat(text))
    except ValueError:
        return None


def _non_empty_str(value: Any) -> str | None:
    if not isinstance(value, str):
        return None
    stripped = value.strip()
    return stripped or None


def _is_number(value: Any) -> TypeGuard[int | float]:
    return isinstance(value, (int, float)) and not isinstance(value, bool)


def _compute_latency_seconds(row: Mapping[str, Any]) -> float | None:
    """Return observation latency in seconds from ``latency`` or ``endTime - startTime``."""
    raw = row.get("latency")
    if _is_number(raw):
        return max(0.0, float(raw))
    start = _try_parse_timestamp(row.get("startTime"))
    end = _try_parse_timestamp(row.get("endTime"))
    if start is not None and end is not None:
        delta = (end - start).total_seconds()
        return max(0.0, round(delta, 6))
    return None


def _normalize_usage(row: Mapping[str, Any]) -> dict[str, int]:
    """Extract integer token usage counters from ``usageDetails`` or legacy flat usage fields."""
    details = row.get("usageDetails")
    usage: dict[str, int] = {}
    if isinstance(details, Mapping):
        for key, val in details.items():
            if _is_number(val):
                usage[str(key)] = int(val)
    if usage:
        return usage
    for src, dst in (
        ("inputUsage", "input"),
        ("outputUsage", "output"),
        ("totalUsage", "total"),
    ):
        val = row.get(src)
        if _is_number(val) and int(val) != 0:
            usage[dst] = int(val)
    return usage


def _normalize_cost(row: Mapping[str, Any]) -> dict[str, Any]:
    """Extract cost fields when present; empty dict when no cost information exists."""
    cost: dict[str, Any] = {}
    for src, dst in (
        ("inputCost", "input"),
        ("outputCost", "output"),
        ("totalCost", "total"),
    ):
        val = row.get(src)
        if _is_number(val):
            cost[dst] = float(val)
    details = row.get("costDetails")
    if isinstance(details, Mapping) and details:
        numeric_details = {str(k): float(v) for k, v in details.items() if _is_number(v)}
        if numeric_details:
            cost["details"] = numeric_details
    return cost


def normalize_observation(row: Mapping[str, Any], *, with_io: bool = False) -> dict[str, Any]:
    """Normalize one raw v2 observation row into the JSONL record shape.

    ``input`` and ``output`` are stripped unless ``with_io=True`` (privacy by default).
    """
    raw_level = _non_empty_str(row.get("level"))
    level = raw_level.upper() if raw_level is not None else "DEFAULT"
    raw_tags = row.get("tags")
    tags = [str(t) for t in raw_tags if t is not None] if isinstance(raw_tags, list) else []
    ttft = row.get("timeToFirstToken")
    record: dict[str, Any] = {
        "id": _non_empty_str(row.get("id")),
        "trace_id": _non_empty_str(row.get("traceId")),
        "parent_observation_id": _non_empty_str(row.get("parentObservationId")),
        "is_root": row.get("isRootObservation")
        if isinstance(row.get("isRootObservation"), bool)
        else None,
        "type": _non_empty_str(row.get("type")),
        "name": _non_empty_str(row.get("name")),
        "trace_name": _non_empty_str(row.get("traceName")),
        "session_id": _non_empty_str(row.get("sessionId")),
        "user_id": _non_empty_str(row.get("userId")),
        "tags": tags,
        "environment": _non_empty_str(row.get("environment")),
        "start_time": _non_empty_str(row.get("startTime")),
        "end_time": _non_empty_str(row.get("endTime")),
        "completion_start_time": _non_empty_str(row.get("completionStartTime")),
        "latency_seconds": _compute_latency_seconds(row),
        "time_to_first_token": float(ttft) if _is_number(ttft) else None,
        "model": _non_empty_str(row.get("model")),
        "internal_model_id": _non_empty_str(row.get("internalModelId") or row.get("modelId")),
        "usage": _normalize_usage(row),
        "cost": _normalize_cost(row),
        "level": level,
        "status_message": _non_empty_str(row.get("statusMessage")),
    }
    if with_io:
        record["input"] = row.get("input")
        record["output"] = row.get("output")
    return record


class LangfuseClient:
    """Read-only HTTP client for Langfuse ``GET /api/public/v2/observations``."""

    def __init__(
        self,
        config: LangfuseConfig,
        *,
        transport: httpx.BaseTransport | None = None,
        timeout: float = 60.0,
    ) -> None:
        self._secrets = (config.public_key, config.secret_key)
        self._client = httpx.Client(
            base_url=config.base_url,
            auth=httpx.BasicAuth(config.public_key, config.secret_key),
            timeout=timeout,
            transport=transport,
        )

    def close(self) -> None:
        self._client.close()

    def __enter__(self) -> LangfuseClient:
        return self

    def __exit__(self, *args: object) -> None:
        self.close()

    def _scrub(self, text: str) -> str:
        """Blank out either key's value wherever it appears in text that may be printed."""
        for secret in self._secrets:
            if secret:
                text = text.replace(secret, "[redacted]")
        return text

    def _describe(self, response: httpx.Response) -> str:
        """An error response as one short line: its ``message``, or the raw body if not JSON."""
        try:
            payload = response.json()
        except ValueError:
            payload = None
        detail = (
            payload.get("message") or payload.get("error") if isinstance(payload, dict) else None
        )
        text = detail if isinstance(detail, str) else response.text
        return self._scrub(" ".join(text.split())[:300]) or "(no message)"

    def _get_observations_page(self, params: Mapping[str, str]) -> dict[str, Any]:
        """One page. A rate-limited request (429) is retried after the wait Langfuse names."""
        for attempt in range(_RATE_LIMIT_RETRIES + 1):
            try:
                response = self._client.get("/api/public/v2/observations", params=dict(params))
            except httpx.HTTPError as exc:
                raise LangfuseApiError(
                    f"Langfuse request failed: {type(exc).__name__}: {self._scrub(str(exc))}"
                ) from exc
            if response.status_code != 429:
                break
            if attempt == _RATE_LIMIT_RETRIES:
                raise LangfuseApiError(
                    "Langfuse API kept rate-limiting GET /api/public/v2/observations (HTTP 429) "
                    f"after {_RATE_LIMIT_RETRIES} waits: {self._describe(response)}"
                )
            wait = _RATE_LIMIT_FALLBACK_WAIT_S
            try:
                body = response.json()
            except ValueError:
                body = None
            details = body.get("details") if isinstance(body, dict) else None
            named = details.get("retryAfterSeconds") if isinstance(details, Mapping) else None
            if _is_number(named):
                wait = max(0.0, min(float(named), _RATE_LIMIT_MAX_WAIT_S))
            _sleep(wait)
        if response.status_code != 200:
            raise LangfuseApiError(
                f"Langfuse API returned HTTP {response.status_code} for "
                f"GET /api/public/v2/observations: {self._describe(response)}"
            )
        try:
            payload = response.json()
        except ValueError as exc:
            raise LangfuseApiError("Langfuse API returned invalid JSON") from exc
        if not isinstance(payload, dict) or not isinstance(payload.get("data"), list):
            raise LangfuseApiError("Langfuse API response missing 'data' list")
        return payload

    def iter_observations(
        self,
        *,
        from_start_time: datetime,
        to_start_time: datetime,
        fields: str = DEFAULT_FIELDS,
        limit: int = MAX_PAGE_LIMIT,
        extra_params: Mapping[str, str] | None = None,
    ) -> list[dict[str, Any]]:
        """Page through ``GET /api/public/v2/observations`` until ``meta.cursor`` is absent."""
        page_limit = max(1, min(int(limit), MAX_PAGE_LIMIT))
        base_params: dict[str, str] = {
            "fields": fields,
            "fromStartTime": format_iso_utc(from_start_time),
            "toStartTime": format_iso_utc(to_start_time),
            "limit": str(page_limit),
        }
        if extra_params:
            base_params.update(extra_params)

        rows: list[dict[str, Any]] = []
        cursor: str | None = None
        seen_cursors: set[str] = set()
        while True:
            params = dict(base_params)
            if cursor is not None:
                params["cursor"] = cursor
            payload = self._get_observations_page(params)
            for item in payload["data"]:
                if isinstance(item, dict):
                    rows.append(item)
            meta = payload.get("meta")
            next_cursor = _non_empty_str(meta.get("cursor")) if isinstance(meta, Mapping) else None
            if not next_cursor:
                break
            if next_cursor in seen_cursors:
                raise LangfuseApiError("Langfuse pagination returned a repeated cursor; aborting")
            seen_cursors.add(next_cursor)
            cursor = next_cursor
        return rows

    def fetch_observations(
        self,
        *,
        from_start_time: datetime,
        to_start_time: datetime,
        session_id: str | None = None,
        with_io: bool = False,
        limit: int = MAX_PAGE_LIMIT,
    ) -> list[dict[str, Any]]:
        """Fetch observations for a time window, optionally scoped to one ``session_id``.

        When ``session_id`` is supplied, fetches matching root rows first to collect all
        ``traceId``s in the session, then fetches every observation of those traces so child spans
        (which do not inherit ``sessionId`` on OTel ingestion) are included.
        """
        fields = FIELDS_WITH_IO if with_io else DEFAULT_FIELDS
        if not session_id:
            return self.iter_observations(
                from_start_time=from_start_time,
                to_start_time=to_start_time,
                fields=fields,
                limit=limit,
            )

        roots = self.iter_observations(
            from_start_time=from_start_time,
            to_start_time=to_start_time,
            fields="core,basic",
            limit=limit,
            extra_params={"sessionId": session_id},
        )
        trace_ids = sorted(
            {tid for row in roots if (tid := _non_empty_str(row.get("traceId"))) is not None}
        )
        if not trace_ids:
            return []

        padded_from = from_start_time - _TRACE_WINDOW_PAD
        padded_to = to_start_time + _TRACE_WINDOW_PAD
        expanded: list[dict[str, Any]] = []
        seen_ids: set[str] = set()
        for offset in range(0, len(trace_ids), TRACE_BATCH_SIZE):
            batch = trace_ids[offset : offset + TRACE_BATCH_SIZE]
            flt = json.dumps(
                [
                    {
                        "type": "stringOptions",
                        "column": "traceId",
                        "operator": "any of",
                        "value": batch,
                    }
                ]
            )
            batch_rows = self.iter_observations(
                from_start_time=padded_from,
                to_start_time=padded_to,
                fields=fields,
                limit=limit,
                extra_params={"filter": flt},
            )
            for row in batch_rows:
                obs_id = _non_empty_str(row.get("id"))
                if obs_id is not None:
                    if obs_id in seen_ids:
                        continue
                    seen_ids.add(obs_id)
                expanded.append(row)
        return expanded


def _sort_by_start(rows: Iterable[dict[str, Any]]) -> list[dict[str, Any]]:
    return sorted(rows, key=lambda r: (r.get("start_time") or "", r.get("id") or ""))


def _trace_start(rows: Sequence[Mapping[str, Any]]) -> str:
    return min((r.get("start_time") or "" for r in rows), default="")


def group_by_trace(
    observations: Iterable[Mapping[str, Any]],
    *,
    with_io: bool = False,
) -> dict[str, list[dict[str, Any]]]:
    """Normalize raw v2 rows and group them by ``trace_id``.

    Inside a trace rows are ordered by start time; traces are ordered by their first row. A row
    with no ``traceId`` (not seen on Langfuse Cloud, but never crash on it) lands in
    ``_unknown_trace``.
    """
    grouped: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for raw in observations:
        obs = normalize_observation(raw, with_io=with_io)
        grouped[obs.get("trace_id") or "_unknown_trace"].append(obs)
    return {
        trace_id: _sort_by_start(rows)
        for trace_id, rows in sorted(grouped.items(), key=lambda kv: (_trace_start(kv[1]), kv[0]))
    }


def _trace_context(rows: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    """Extract trace-level attributes from the root row (falling back to any row that has them)."""
    root = next(
        (r for r in rows if r.get("is_root") is True),
        next((r for r in rows if r.get("parent_observation_id") is None), rows[0] if rows else {}),
    )
    session_id = root.get("session_id") or next(
        (r.get("session_id") for r in rows if r.get("session_id")), None
    )
    user_id = root.get("user_id") or next(
        (r.get("user_id") for r in rows if r.get("user_id")), None
    )
    trace_name = (
        root.get("trace_name")
        or next((r.get("trace_name") for r in rows if r.get("trace_name")), None)
        or root.get("name")
    )
    tags: list[str] = []
    for r in (root, *rows):
        row_tags = r.get("tags")
        if isinstance(row_tags, list) and row_tags:
            tags = [str(t) for t in row_tags]
            break
    return {
        "root": root,
        "session_id": session_id,
        "user_id": user_id,
        "trace_name": trace_name,
        "tags": tags,
    }


def summarize_traces(
    traces: Mapping[str, Sequence[Mapping[str, Any]]],
    *,
    from_start_time: datetime | None = None,
    to_start_time: datetime | None = None,
    session_filter: str | None = None,
    with_io: bool = False,
) -> dict[str, Any]:
    """Build aggregate metrics over grouped, normalized trace observations."""
    total_obs = 0
    level_counts: Counter[str] = Counter()
    error_by_name: Counter[str] = Counter()
    error_traces = 0

    name_counts: Counter[str] = Counter()
    name_types: dict[str, set[str]] = defaultdict(set)
    name_errors: Counter[str] = Counter()
    name_warnings: Counter[str] = Counter()
    name_latencies: dict[str, list[float]] = defaultdict(list)
    name_ttft: dict[str, list[float]] = defaultdict(list)
    traces_without_session = 0

    models: Counter[str] = Counter()
    total_input_tokens = 0
    total_cached_tokens = 0
    total_output_tokens = 0
    total_tokens = 0
    generations = 0
    costed_generations = 0
    uncosted_generations = 0
    total_cost_usd = 0.0

    sessions_agg: dict[str, dict[str, Any]] = {}

    for trace_id, rows in traces.items():
        ctx = _trace_context(rows)
        trace_has_error = False
        trace_tools: list[str] = []
        trace_has_confirm = False
        trace_starts: list[str] = []
        trace_ends: list[str] = []

        for row in rows:
            total_obs += 1
            obs_name = _non_empty_str(row.get("name")) or "(unnamed)"
            obs_type = _non_empty_str(row.get("type")) or "UNKNOWN"
            level = (_non_empty_str(row.get("level")) or "DEFAULT").upper()

            level_counts[level] += 1
            name_counts[obs_name] += 1
            name_types[obs_name].add(obs_type)
            if level == "ERROR":
                trace_has_error = True
                name_errors[obs_name] += 1
                error_by_name[obs_name] += 1
            elif level == "WARNING":
                name_warnings[obs_name] += 1

            lat = row.get("latency_seconds")
            if _is_number(lat):
                name_latencies[obs_name].append(float(lat))
            ttft = row.get("time_to_first_token")
            if _is_number(ttft):
                name_ttft[obs_name].append(float(ttft))

            if obs_type == "TOOL":
                trace_tools.append(obs_name)
            if obs_name == "confirm":
                trace_has_confirm = True

            if st := _non_empty_str(row.get("start_time")):
                trace_starts.append(st)
            if et := _non_empty_str(row.get("end_time")):
                trace_ends.append(et)

            if obs_type == "GENERATION":
                generations += 1
                model = _non_empty_str(row.get("model")) or "(unknown)"
                models[model] += 1
                usage = row.get("usage")
                if isinstance(usage, Mapping):
                    total_input_tokens += int(usage.get("input", 0) or 0)
                    total_cached_tokens += int(usage.get("input_cache_read", 0) or 0)
                    total_output_tokens += int(usage.get("output", 0) or 0)
                    total_tokens += int(usage.get("total", 0) or 0)
                cost = row.get("cost")
                cost_total = cost.get("total") if isinstance(cost, Mapping) else None
                if _is_number(cost_total) and float(cost_total) > 0.0:
                    costed_generations += 1
                    total_cost_usd += float(cost_total)
                else:
                    uncosted_generations += 1

        if trace_has_error:
            error_traces += 1

        sid = ctx["session_id"]
        if not sid:
            traces_without_session += 1
        else:
            entry = sessions_agg.setdefault(
                sid,
                {
                    "session_id": sid,
                    "user_id": ctx["user_id"],
                    "traces": 0,
                    "start_time": None,
                    "end_time": None,
                    "tags": set(),
                    "tools": [],
                    "has_confirm": False,
                    "error_traces": 0,
                    "trace_ids": [],
                },
            )
            entry["traces"] += 1
            entry["trace_ids"].append(trace_id)
            entry["tags"].update(ctx["tags"])
            entry["tools"].extend(trace_tools)
            if trace_has_confirm:
                entry["has_confirm"] = True
            if trace_has_error:
                entry["error_traces"] += 1
            if trace_starts:
                t_start = min(trace_starts)
                if entry["start_time"] is None or t_start < entry["start_time"]:
                    entry["start_time"] = t_start
            if trace_ends:
                t_end = max(trace_ends)
                if entry["end_time"] is None or t_end > entry["end_time"]:
                    entry["end_time"] = t_end

    by_name: dict[str, dict[str, Any]] = {}
    for name in sorted(name_counts, key=lambda n: (-name_counts[n], n)):
        lats = name_latencies.get(name, [])
        p50 = percentile(lats, 50)
        p90 = percentile(lats, 90)
        ttfts = name_ttft.get(name, [])
        ttft_p50 = percentile(ttfts, 50)
        ttft_p90 = percentile(ttfts, 90)
        by_name[name] = {
            "count": name_counts[name],
            "types": sorted(name_types[name]),
            "errors": name_errors.get(name, 0),
            "warnings": name_warnings.get(name, 0),
            "latency_count": len(lats),
            "latency_p50_s": round(p50, 4) if p50 is not None else None,
            "latency_p90_s": round(p90, 4) if p90 is not None else None,
            "ttft_count": len(ttfts),
            "ttft_p50_s": round(ttft_p50, 4) if ttft_p50 is not None else None,
            "ttft_p90_s": round(ttft_p90, 4) if ttft_p90 is not None else None,
        }

    sessions_list = [
        {
            "session_id": s["session_id"],
            "user_id": s["user_id"],
            "traces": s["traces"],
            "start_time": s["start_time"],
            "end_time": s["end_time"],
            "tags": sorted(s["tags"]),
            "tools": s["tools"],
            "hold_tools": sorted({t for t in s["tools"] if t.startswith("hold_")}),
            "has_confirm": s["has_confirm"],
            "error_traces": s["error_traces"],
            "trace_ids": s["trace_ids"],
        }
        for s in sorted(sessions_agg.values(), key=lambda x: x["start_time"] or "")
    ]

    return {
        "window": {
            "from": format_iso_utc(from_start_time) if from_start_time else None,
            "to": format_iso_utc(to_start_time) if to_start_time else None,
        },
        "session_filter": session_filter,
        "with_io": with_io,
        "observations": total_obs,
        "traces": len(traces),
        "traces_without_session": traces_without_session,
        "sessions": len(sessions_list),
        "by_level": dict(sorted(level_counts.items())),
        "error_counts": {
            "observations": level_counts.get("ERROR", 0),
            "traces": error_traces,
            "by_name": dict(sorted(error_by_name.items(), key=lambda kv: (-kv[1], kv[0]))),
        },
        "by_name": by_name,
        "usage": {
            "generations": generations,
            "models": dict(models.most_common()),
            "input_tokens": total_input_tokens,
            "cached_input_tokens": total_cached_tokens,
            "output_tokens": total_output_tokens,
            "total_tokens": total_tokens,
            "total_cost_usd": round(total_cost_usd, 6) if costed_generations > 0 else None,
            "costed_generations": costed_generations,
            "uncosted_generations": uncosted_generations,
        },
        "sessions_detail": sessions_list,
    }


def _safe_trace_filename(trace_id: str) -> str:
    if _SAFE_FILENAME_RE.fullmatch(trace_id) and trace_id not in {".", ".."}:
        return f"{trace_id}.jsonl"
    digest = hashlib.sha256(trace_id.encode("utf-8")).hexdigest()[:16]
    return f"trace-{digest}.jsonl"


def check_output_dir(out_dir: Path) -> None:
    """Refuse an output directory that already holds traces from an earlier pull.

    Files are only ever added, never removed, so a second pull into the same directory would leave
    traces of an older window beside the new ``summary.json`` — which then undercounts them.
    """
    traces_dir = out_dir / "traces"
    if traces_dir.is_dir() and any(traces_dir.glob("*.jsonl")):
        raise OutputDirError(
            f"{traces_dir} already holds trace file(s) from an earlier pull; "
            "pass a new or empty --out directory"
        )


def write_pull_output(
    out_dir: Path,
    traces: Mapping[str, Sequence[Mapping[str, Any]]],
    summary: Mapping[str, Any],
) -> tuple[Path, list[Path]]:
    """Write ``<out_dir>/traces/<trace_id>.jsonl`` and ``<out_dir>/summary.json``."""
    check_output_dir(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    traces_dir = out_dir / "traces"
    traces_dir.mkdir(parents=True, exist_ok=True)

    written: list[Path] = []
    for trace_id, rows in traces.items():
        path = traces_dir / _safe_trace_filename(trace_id)
        with path.open("w", encoding="utf-8") as fh:
            for row in rows:
                fh.write(json.dumps(row, sort_keys=True) + "\n")
        written.append(path)

    summary_path = out_dir / "summary.json"
    summary_path.write_text(json.dumps(summary, indent=2, sort_keys=False) + "\n", encoding="utf-8")
    return summary_path, written


def load_traces_from_dir(
    pull_dir: Path, *, session_id: str | None = None, with_io: bool = False
) -> dict[str, list[dict[str, Any]]]:
    """Load what :func:`write_pull_output` wrote, as :func:`group_by_trace` shapes it.

    Reads ``<pull_dir>/traces`` (or ``pull_dir`` itself when it holds the ``*.jsonl`` files) and
    keeps only the traces of ``session_id``. ``input`` and ``output`` are dropped from every row
    unless ``with_io`` is set, whatever the files hold.
    """
    traces_dir = pull_dir / "traces" if (pull_dir / "traces").is_dir() else pull_dir
    if not traces_dir.is_dir():
        raise FileNotFoundError(f"trace directory not found: {traces_dir}")

    loaded: dict[str, list[dict[str, Any]]] = {}
    for path in sorted(traces_dir.glob("*.jsonl")):
        rows: list[dict[str, Any]] = []
        with path.open("r", encoding="utf-8") as fh:
            for line in fh:
                stripped = line.strip()
                if stripped:
                    rows.append(json.loads(stripped))
        if not rows:
            continue
        trace_id = _non_empty_str(rows[0].get("trace_id")) or path.stem
        if session_id is not None and _trace_context(rows)["session_id"] != session_id:
            continue
        if not with_io:
            rows = [{k: v for k, v in row.items() if k not in ("input", "output")} for row in rows]
        loaded[trace_id] = _sort_by_start(rows)

    return {
        trace_id: rows
        for trace_id, rows in sorted(loaded.items(), key=lambda kv: (_trace_start(kv[1]), kv[0]))
    }


def format_pull_summary(summary: Mapping[str, Any], *, out_dir: Path) -> str:
    """Format a concise human-readable summary of a pull run."""
    lines: list[str] = []
    win = summary.get("window") or {}
    lines.append(f"Langfuse pull: {win.get('from')} -> {win.get('to')}")
    if summary.get("session_filter"):
        lines.append(f"Session filter: {summary['session_filter']}")
    lines.append(
        f"Totals: {summary['traces']} trace(s), {summary['sessions']} session(s), "
        f"{summary['observations']} observation(s) (io={'included' if summary.get('with_io') else 'dropped'})"
    )
    if summary.get("traces_without_session"):
        lines.append(f"Traces without a session id: {summary['traces_without_session']}")
    levels = summary.get("by_level") or {}
    if levels:
        lines.append("Levels: " + ", ".join(f"{k}={v}" for k, v in levels.items()))
    errs = summary.get("error_counts") or {}
    if errs.get("observations"):
        err_names = errs.get("by_name") or {}
        detail = ", ".join(f"{k}={v}" for k, v in err_names.items())
        lines.append(
            f"Errors: {errs['observations']} observation(s) across {errs['traces']} trace(s) ({detail})"
        )
    usage = summary.get("usage") or {}
    if usage.get("generations"):
        models_str = ", ".join(f"{m} ({c})" for m, c in (usage.get("models") or {}).items())
        cost_str = (
            f"${usage['total_cost_usd']:.6f}"
            if usage.get("total_cost_usd") is not None
            else f"unreported ({usage['uncosted_generations']}/{usage['generations']} generations null/0)"
        )
        lines.append(
            f"Generations: {usage['generations']} [{models_str}] | "
            f"tokens: {usage['input_tokens']:,} in + {usage['cached_input_tokens']:,} cached / "
            f"{usage['output_tokens']:,} out ({usage['total_tokens']:,} total) | cost: {cost_str}"
        )

    by_name = summary.get("by_name") or {}
    if by_name:
        lines.append("")
        lines.append(
            f"{'Observation':26} {'Type':12} {'Count':>6} {'Err':>4} "
            f"{'p50(s)':>8} {'p90(s)':>8} {'ttft p50':>9} {'ttft p90':>9}"
        )
        lines.append("-" * 88)
        for name, stats in by_name.items():
            types = ",".join(stats["types"])[:12]
            p50 = f"{stats['latency_p50_s']:.3f}" if stats["latency_p50_s"] is not None else "-"
            p90 = f"{stats['latency_p90_s']:.3f}" if stats["latency_p90_s"] is not None else "-"
            t50 = f"{stats['ttft_p50_s']:.3f}" if stats.get("ttft_p50_s") is not None else "-"
            t90 = f"{stats['ttft_p90_s']:.3f}" if stats.get("ttft_p90_s") is not None else "-"
            lines.append(
                f"{name[:26]:26} {types:12} {stats['count']:>6} {stats['errors']:>4} "
                f"{p50:>8} {p90:>8} {t50:>9} {t90:>9}"
            )

    lines.append("")
    lines.append(f"Output: {out_dir}")
    return "\n".join(lines)


# --- session timeline rendering ------------------------------------------------------------------


def _fmt_clock(iso_ts: str | None) -> str:
    if not iso_ts:
        return "--:--:--.---"
    parsed = _try_parse_timestamp(iso_ts)
    if parsed is None:
        return iso_ts
    return parsed.strftime("%H:%M:%S.%f")[:-3]


def _fmt_lat(seconds: Any) -> str:
    if not _is_number(seconds):
        return "n/a"
    return f"{float(seconds):.3f}s"


def _fmt_usage(usage: Any) -> str:
    if not isinstance(usage, Mapping) or not usage:
        return "no usage"
    parts: list[str] = []
    if "input" in usage:
        parts.append(f"in={usage['input']}")
    if "input_cache_read" in usage:
        parts.append(f"cached={usage['input_cache_read']}")
    if "output" in usage:
        parts.append(f"out={usage['output']}")
    if not parts and "total" in usage:
        parts.append(f"total={usage['total']}")
    return ", ".join(parts) if parts else "no usage"


def _describe_confirm(
    confirm_row: Mapping[str, Any],
    children: Sequence[Mapping[str, Any]],
    has_later_agent: bool,
) -> tuple[str, str]:
    """Classify one ``confirm`` span as ``(label, state)`` from what the trace can show.

    A paused ``confirm`` is the interrupt: the span ends with a status message (the ``GraphInterrupt``
    error text, masked on export) and nothing follows it. A resumed ``confirm`` carries no status and
    is followed by ``route_confirm`` and usually another ``agent`` pass. Which way the caller answered
    — commit, release, a change of course — leaves no mark: the commit is a capability call inside
    the node, not a tool, so it has no span of its own.
    """
    if (confirm_row.get("level") or "DEFAULT").upper() == "ERROR":
        return "ERROR in confirm", "error"
    judged = any(c.get("type") == "GENERATION" for c in children)
    routed = any(c.get("name") == "route_confirm" for c in children)
    status = _non_empty_str(confirm_row.get("status_message"))
    if routed or has_later_agent:
        how = "model-judged inside confirm" if judged else "commit / release / redirect"
        if has_later_agent:
            return f"resolved ({how}; which one is not in the trace)", "resolved_agent"
        return f"resolved ({how}; which one is not in the trace)", "resolved_end"
    if status is not None:
        what = "re-asked after a side reply" if judged else "gate asked, waiting for the caller"
        return f"paused: interrupt raised ({what})", "paused"
    return "ended without interrupt (outcome not in the trace)", "resolved_end"


def format_session_timeline(
    session_id: str,
    traces: Mapping[str, Sequence[Mapping[str, Any]]],
    *,
    with_io: bool = False,
) -> str:
    """Render one session's traces as a chronological turn-by-turn timeline.

    Per turn: the root's start time and wall time, then in start order every ``agent`` pass (model,
    latency, tokens), every ``gate`` with its tool spans, and every ``confirm``; last a one-line
    outcome. The ``trim``, ``route``, ``route_gate`` and ``route_confirm`` spans are graph routing
    of about a millisecond and are not printed. A turn that begins with ``confirm`` is the caller
    answering an open gate, not a new request.
    """
    ordered = sorted(traces.items(), key=lambda kv: (_trace_start(kv[1]), kv[0]))
    if not ordered:
        return f"Session {session_id}: no traces found."

    all_rows = [r for _, rows in ordered for r in rows]
    first_ctx = _trace_context(ordered[0][1])
    all_tags = sorted({tag for _, rows in ordered for tag in _trace_context(rows)["tags"]})
    starts = [r["start_time"] for r in all_rows if r.get("start_time")]
    ends = [r["end_time"] for r in all_rows if r.get("end_time")]
    models = sorted(
        {r["model"] for r in all_rows if r.get("type") == "GENERATION" and r.get("model")}
    )
    summary = summarize_traces(dict(ordered), session_filter=session_id, with_io=with_io)
    usage = summary["usage"]

    lines: list[str] = []
    lines.append(f"Session: {session_id}")
    lines.append(
        f"User: {first_ctx['user_id'] or '(unknown)'} | "
        f"Tags: {', '.join(all_tags) if all_tags else '(none)'} | "
        f"Turns: {len(ordered)} | Models: {', '.join(models) if models else '(none)'}"
    )
    if starts:
        first_ts = min(starts)
        last_ts = max(ends) if ends else max(starts)
        t0 = _try_parse_timestamp(first_ts)
        t1 = _try_parse_timestamp(last_ts)
        span = f" ({(t1 - t0).total_seconds():.1f}s span)" if t0 and t1 else ""
        lines.append(f"Window: {first_ts} -> {last_ts}{span}")
    cost_note = (
        f"${usage['total_cost_usd']:.6f}"
        if usage["total_cost_usd"] is not None
        else f"unreported ({usage['uncosted_generations']}/{usage['generations']} generations null/0)"
    )
    lines.append(
        f"Usage: {usage['generations']} generation(s), "
        f"{usage['input_tokens']:,} in + {usage['cached_input_tokens']:,} cached / "
        f"{usage['output_tokens']:,} out | Cost: {cost_note} | "
        f"Errors: {summary['error_counts']['observations']} obs / {summary['error_counts']['traces']} turn(s)"
    )
    lines.append("")

    for turn_index, (trace_id, rows) in enumerate(ordered, start=1):
        ctx = _trace_context(rows)
        root = ctx["root"]
        root_id = root.get("id")
        kids: dict[str | None, list[Mapping[str, Any]]] = defaultdict(list)
        by_id = {r.get("id"): r for r in rows if r.get("id")}
        for r in rows:
            kids[r.get("parent_observation_id")].append(r)

        top_children = sorted(
            kids.get(root_id, []),
            key=lambda r: (r.get("start_time") or "", r.get("id") or ""),
        )
        # Include any rows whose parent is missing from this trace so nothing is silently dropped.
        orphans = [
            r
            for r in rows
            if r is not root
            and r.get("parent_observation_id") not in by_id
            and r not in top_children
        ]
        top_steps = sorted(
            [*top_children, *orphans],
            key=lambda r: (r.get("start_time") or "", r.get("id") or ""),
        )

        names_in_order = [r.get("name") for r in top_steps]
        is_confirm_resume = (
            bool(names_in_order) and names_in_order[0] == "confirm" and "trim" not in names_in_order
        )
        turn_kind = "confirm resume" if is_confirm_resume else "caller turn"
        turn_tags = f" [{', '.join(ctx['tags'])}]" if ctx["tags"] else ""
        root_err = " [ERROR]" if (root.get("level") or "").upper() == "ERROR" else ""
        lines.append(
            f"Turn {turn_index}  [{_fmt_clock(root.get('start_time'))}]  "
            f"{turn_kind}  trace={trace_id}  total={_fmt_lat(root.get('latency_seconds'))}"
            f"{turn_tags}{root_err}"
        )
        if with_io and "input" in root:
            lines.append(f"  input:  {_preview_io(root.get('input'))}")

        tools_ran: list[str] = []
        hold_tools: list[str] = []
        confirm_states: list[tuple[str, Any]] = []
        turn_errors: list[str] = []
        agent_passes = 0

        for idx, step in enumerate(top_steps):
            step_name = _non_empty_str(step.get("name")) or "(unnamed)"
            step_type = _non_empty_str(step.get("type")) or "UNKNOWN"
            step_level = (_non_empty_str(step.get("level")) or "DEFAULT").upper()
            step_kids = sorted(
                kids.get(step.get("id"), []),
                key=lambda r: (r.get("start_time") or "", r.get("id") or ""),
            )
            if step_level == "ERROR":
                turn_errors.append(step_name)

            if step_name == "trim":
                continue

            if step_name == "agent" or step_type == "AGENT":
                agent_passes += 1
                gens = [c for c in step_kids if c.get("type") == "GENERATION"]
                if gens:
                    for gen in gens:
                        gen_level = (gen.get("level") or "DEFAULT").upper()
                        if gen_level == "ERROR":
                            turn_errors.append(_non_empty_str(gen.get("name")) or "GENERATION")
                        err_tag = (
                            f" ERROR({gen.get('status_message') or 'no msg'})"
                            if gen_level == "ERROR"
                            else ""
                        )
                        lines.append(
                            f"  -> agent #{agent_passes} [{gen.get('model') or '?'}] "
                            f"{_fmt_lat(gen.get('latency_seconds'))} "
                            f"({_fmt_usage(gen.get('usage'))}){err_tag}"
                        )
                else:
                    err_tag = (
                        f" ERROR({step.get('status_message') or 'no msg'})"
                        if step_level == "ERROR"
                        else ""
                    )
                    lines.append(
                        f"  -> agent #{agent_passes} {_fmt_lat(step.get('latency_seconds'))}{err_tag}"
                    )
                continue

            if step_name == "gate":
                tool_spans = [c for c in step_kids if c.get("type") == "TOOL"]
                if tool_spans:
                    parts: list[str] = []
                    for tool in tool_spans:
                        t_name = _non_empty_str(tool.get("name")) or "(unnamed)"
                        t_level = (tool.get("level") or "DEFAULT").upper()
                        tools_ran.append(t_name)
                        if t_name.startswith("hold_"):
                            hold_tools.append(t_name)
                        if t_level == "ERROR":
                            turn_errors.append(t_name)
                            parts.append(
                                f"{t_name}({_fmt_lat(tool.get('latency_seconds'))}, ERROR)"
                            )
                        else:
                            parts.append(f"{t_name}({_fmt_lat(tool.get('latency_seconds'))})")
                    lines.append(
                        f"  -> gate {_fmt_lat(step.get('latency_seconds'))}: " + ", ".join(parts)
                    )
                else:
                    err_tag = " [ERROR]" if step_level == "ERROR" else ""
                    lines.append(
                        f"  -> gate {_fmt_lat(step.get('latency_seconds'))}: (no tool spans){err_tag}"
                    )
                continue

            if step_name == "confirm":
                has_later_agent = any(
                    s.get("name") == "agent" or s.get("type") == "AGENT"
                    for s in top_steps[idx + 1 :]
                )
                desc, state_code = _describe_confirm(step, step_kids, has_later_agent)
                confirm_states.append((state_code, step.get("latency_seconds")))
                lines.append(f"  -> confirm {_fmt_lat(step.get('latency_seconds'))}: {desc}")
                for gen in (c for c in step_kids if c.get("type") == "GENERATION"):
                    gen_name = _non_empty_str(gen.get("name")) or "GENERATION"
                    gen_level = (gen.get("level") or "DEFAULT").upper()
                    if gen_level == "ERROR":
                        turn_errors.append(gen_name)
                    err_tag = (
                        f" ERROR({gen.get('status_message') or 'no msg'})"
                        if gen_level == "ERROR"
                        else ""
                    )
                    lines.append(
                        f"       model call inside confirm [{gen.get('model') or '?'}] "
                        f"{_fmt_lat(gen.get('latency_seconds'))} "
                        f"({_fmt_usage(gen.get('usage'))}){err_tag}"
                    )
                continue

            # Fallback for any other top-level span (e.g. direct TOOL/GENERATION/custom node).
            err_tag = " [ERROR]" if step_level == "ERROR" else ""
            lines.append(
                f"  -> {step_type.lower()} {step_name} {_fmt_lat(step.get('latency_seconds'))}{err_tag}"
            )

        if with_io and "output" in root:
            lines.append(f"  output: {_preview_io(root.get('output'))}")

        outcome = _summarize_turn_outcome(
            tools_ran=tools_ran,
            hold_tools=hold_tools,
            confirm_states=confirm_states,
            turn_errors=turn_errors,
            agent_passes=agent_passes,
            root_error=(root.get("level") or "").upper() == "ERROR",
        )
        lines.append(f"  => outcome: {outcome}")
        lines.append("")

    return "\n".join(lines).rstrip()


def _preview_io(value: Any, max_chars: int = 160) -> str:
    if value is None:
        return "null"
    text = value if isinstance(value, str) else json.dumps(value)
    text = " ".join(text.split())
    return text if len(text) <= max_chars else text[: max_chars - 3] + "..."


def _summarize_turn_outcome(
    *,
    tools_ran: Sequence[str],
    hold_tools: Sequence[str],
    confirm_states: Sequence[tuple[str, Any]],
    turn_errors: Sequence[str],
    agent_passes: int,
    root_error: bool,
) -> str:
    if root_error or turn_errors:
        unique_errs = list(dict.fromkeys(turn_errors)) or ["trace"]
        return f"ERROR ({', '.join(unique_errs)})"
    if confirm_states:
        last_state, last_lat = confirm_states[-1]
        if last_state == "paused":
            if hold_tools:
                return (
                    f"hold proposed ({', '.join(hold_tools)}) -> gate asked, "
                    "waiting for the caller's answer"
                )
            return "gate still open: re-asked, waiting for the caller's answer"
        if last_state == "resolved_agent":
            return (
                f"gate resolved ({_fmt_lat(last_lat)}) -> agent replied. "
                "NOT in the trace: committed or released"
            )
        if last_state == "resolved_end":
            return (
                f"gate resolved ({_fmt_lat(last_lat)}) -> fixed reply. "
                "NOT in the trace: committed or released"
            )
    if tools_ran:
        return f"tools ran ({', '.join(tools_ran)}) -> agent replied"
    if agent_passes:
        return "agent replied (no tool calls)"
    return "completed (no agent/tool spans recorded)"


# --- CLI -----------------------------------------------------------------------------------------


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m concierge.evals langfuse",
        description="Pull Langfuse v2 observations (read-only) and inspect session timelines.",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    pull_cmd = sub.add_parser(
        "pull",
        help="Page v2 observations, write one JSONL per trace plus summary.json.",
    )
    pull_cmd.add_argument(
        "--since",
        required=True,
        help="Lookback duration (e.g. 7d, 24h, 30m) or UTC ISO 8601 timestamp.",
    )
    pull_cmd.add_argument(
        "--until",
        default=None,
        help="Optional upper bound UTC ISO 8601 timestamp (default: now).",
    )
    pull_cmd.add_argument(
        "--session",
        dest="session_id",
        default=None,
        help="Pull only traces belonging to this Langfuse sessionId.",
    )
    pull_cmd.add_argument(
        "--out",
        required=True,
        type=Path,
        help="Output directory for traces/<trace_id>.jsonl and summary.json.",
    )
    pull_cmd.add_argument(
        "--with-io",
        action="store_true",
        help="Include observation input/output fields (dropped by default for privacy).",
    )
    pull_cmd.add_argument(
        "--limit",
        type=int,
        default=MAX_PAGE_LIMIT,
        help=f"Page size per API call (1..{MAX_PAGE_LIMIT}, default {MAX_PAGE_LIMIT}).",
    )

    session_cmd = sub.add_parser(
        "session",
        help="Print one session as a turn-by-turn timeline.",
    )
    session_cmd.add_argument("session_id", help="Langfuse sessionId to inspect.")
    session_cmd.add_argument(
        "--since",
        default="30d",
        help="Lookback window when querying Langfuse live (default: 30d).",
    )
    session_cmd.add_argument(
        "--until",
        default=None,
        help="Optional upper bound UTC ISO 8601 timestamp (default: now).",
    )
    session_cmd.add_argument(
        "--with-io",
        action="store_true",
        help="Include observation input/output previews (dropped by default).",
    )
    session_cmd.add_argument(
        "--from-dir",
        type=Path,
        default=None,
        help="Read traces from a previously pulled output directory instead of querying Langfuse.",
    )
    return parser


def _resolve_window(since: str, until: str | None, anchor: datetime) -> tuple[datetime, datetime]:
    """``(--since, --until)`` as a ``(from, to)`` pair of UTC datetimes; ``to`` defaults to now."""
    to_time = parse_iso_timestamp(until, flag="--until") if until else anchor
    from_time = parse_since(since, now=to_time)
    if from_time >= to_time:
        raise ValueError("--since must be earlier than --until")
    return from_time, to_time


def langfuse_main(
    argv: list[str] | None = None,
    *,
    environ: Mapping[str, str] | None = None,
    transport: httpx.BaseTransport | None = None,
    now: datetime | None = None,
) -> int:
    """CLI entrypoint for ``python -m concierge.evals langfuse ...``.

    Exit codes: ``0`` done; ``1`` the Langfuse API failed or the session has no traces in the
    window; ``2`` bad invocation (argparse's own), missing credentials, or an unusable directory.
    """
    args = _build_parser().parse_args(argv)
    anchor = _ensure_utc(now or datetime.now(UTC))
    is_pull = args.command == "pull"
    offline = not is_pull and args.from_dir is not None
    # Both subcommands carry a session: `pull --session ID` (optional), `session ID` (required).
    session_id: str | None = args.session_id
    if session_id is not None and not session_id.strip():
        # An empty id would filter nothing and pass the whole window off as one session.
        print("error: the session id must not be empty", file=sys.stderr)
        return 2

    window: tuple[datetime, datetime] | None = None
    config: LangfuseConfig | None = None
    try:
        if is_pull:
            check_output_dir(args.out)
        if not offline:
            window = _resolve_window(args.since, args.until, anchor)
            config = LangfuseConfig.from_env(environ)
    except (LangfuseConfigError, OutputDirError, ValueError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2

    try:
        traces: dict[str, list[dict[str, Any]]]
        if offline:
            assert args.from_dir is not None
            traces = load_traces_from_dir(
                args.from_dir, session_id=session_id, with_io=args.with_io
            )
        else:
            assert config is not None and window is not None
            with LangfuseClient(config, transport=transport) as client:
                raw_rows = client.fetch_observations(
                    from_start_time=window[0],
                    to_start_time=window[1],
                    session_id=session_id,
                    with_io=args.with_io,
                    limit=getattr(args, "limit", MAX_PAGE_LIMIT),
                )
            traces = group_by_trace(raw_rows, with_io=args.with_io)
    except LangfuseApiError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1
    except (OSError, ValueError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2

    if is_pull:
        assert window is not None
        summary = summarize_traces(
            traces,
            from_start_time=window[0],
            to_start_time=window[1],
            session_filter=session_id,
            with_io=args.with_io,
        )
        write_pull_output(args.out, traces, summary)
        print(format_pull_summary(summary, out_dir=args.out))
        return 0

    if not traces:
        where = str(args.from_dir) if offline else f"--since {args.since}"
        print(
            f"Session {session_id}: no traces found in {where}; widen --since.",
            file=sys.stderr,
        )
        return 1
    print(format_session_timeline(session_id or "", traces, with_io=args.with_io))
    return 0
