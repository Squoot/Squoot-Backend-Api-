"""Every calendar write is safe to fail: scope, retry, outcome unknown, read-only, log, own token.

Spec: ``_spec/features/concierge-calendar-write/`` (Orkateq/squoot_AI#233), task T4 (#237).
Criteria proved here, by id: FR-027 (a token that lists scopes without ``calendar:write`` is refused
before the backend), FR-028 (a write with no answer is retried once), FR-029 (the retry makes no
second item), FR-030 (a second silence is the fixed could-not-confirm sentence), FR-045 (a write cut
off before its answer is outcome unknown, never "nothing came of it"), FR-048 (read-only mode
refuses every calendar write with a plain sentence), FR-049 (one log line per attempt: operation,
scope, outcome, and no title, note or location text) and INV-006 (each write acts as its own
caller only). Test cases TC-027, TC-028, TC-029, TC-049, TC-052, TC-053 and TC-039 are named in
each test.

The interface these tests define for the implementer, beyond T2's ``add_calendar_item``:

- The create body carries a ``uid`` (Go dedupes on it per calendar). It is derived from the
  conversation thread id plus the tool call id: the same thread and call id give the same ``uid``,
  another call id or another thread gives another one. A retry resends the SAME ``uid`` to the SAME
  calendar route.
- A write that gets no answer (``httpx.ReadTimeout``) is retried exactly once. Two silences end in
  a fixed sentence saying the change could not be confirmed and to check their calendar.
- ``brain/context.py``'s cut-off placeholder for an unanswered ``add_calendar_item`` call says the
  outcome is unknown; it never says "nothing came of it".
- ``Principal.scopes`` non-empty and lacking ``calendar:write``: refused, zero requests. Empty
  ``scopes`` (a token without ``scopes[]``): allowed, as today.
- ``CONCIERGE_READ_ONLY_MODE=true``: zero write requests, and a plain sentence about calendar
  changes (never "booking").
- A ``concierge.*`` stdlib log record per write attempt whose message holds the operation
  (``add_calendar_item``), the scope (``calendar:write``) and the outcome as a word (a saved write
  ``ok`` / ``saved`` / ``created``; a refusal ``refused`` / ``denied``; a silence ``unknown`` /
  ``timeout``), and no title, notes or location text anywhere in any ``concierge.*`` record.

Every request goes through the real ``HttpxTransport`` into ``httpx.MockTransport``, as
``test_calendar_write_create.py`` does, so URL, method, bearer, body and request order are all real.
"""

from __future__ import annotations

import asyncio
import json
import logging
import re
from collections.abc import Callable, Iterator
from datetime import UTC, datetime
from typing import Any

import httpx
import pytest
from langchain_core.messages import AIMessage, HumanMessage, ToolMessage
from langchain_core.runnables import RunnableConfig
from langgraph.checkpoint.memory import InMemorySaver

from concierge.brain.graph import build_graph
from concierge.config import get_settings
from concierge.tools import TOOL_SCOPES, build_tools
from concierge.tools.backend_http import (
    CALENDARS_PATH,
    DATA_CONSENTS_PATH,
    HttpBackend,
    HttpxTransport,
)
from concierge.tools.handles import InMemoryHandleStore
from concierge.tools.principal import PRINCIPAL_CONFIG_KEY, Principal

WRITE = "add_calendar_item"
SCOPE = "calendar:write"
ALICE = Principal(user_id="usr_alice", access_token="tok-alice")
BOB = Principal(user_id="usr_bob", access_token="tok-bob")
# Monday 2 November 2026, mid-morning in London (GMT since 25 October).
NOW = datetime(2026, 11, 2, 10, 0, tzinfo=UTC)
TOMORROW = "2026-11-03"
THREAD = "usr_alice:calwrite"

# Each caller's own calendars: the same name, different identities.
CALENDARS: dict[str, dict[str, str]] = {
    "Bearer tok-alice": {"personal": "cal-alice-personal", "bookings": "cal-alice-bookings"},
    "Bearer tok-bob": {"personal": "cal-bob-personal", "bookings": "cal-bob-bookings"},
}

TITLE = "Dinner with Sam"
NOTES = "Ask about the peanut allergy"
LOCATION = "Dishoom Kings Cross"
DINNER_ARGS: dict[str, Any] = {
    "kind": "event",
    "title": TITLE,
    "day": TOMORROW,
    "start": "19:00",
    "end": "21:00",
    "calendar": "Personal",
    "notes": NOTES,
    "location": LOCATION,
}
# The words of the item that must never reach a log line (FR-049).
PRIVATE_TEXT = (TITLE, "Sam", NOTES, "peanut", LOCATION, "Dishoom")


class FakeSquoot:
    """squoot_be for any number of callers, keyed by bearer: consents, calendars, profile, create.

    The create route behaves as Go's does (``items_repository.go``): an item is unique per
    calendar by its ``uid``, so a resent create with the same ``uid`` returns the item already
    made rather than a second one. A write told to time out is still RECEIVED and stored before
    the answer is lost — the case a retry exists for.
    """

    def __init__(self, *, write_timeouts: int = 0) -> None:
        self.write_timeouts = write_timeouts
        self.requests: list[httpx.Request] = []
        # (calendar_id, uid) -> item. A body without a uid is always a new item.
        self.items: dict[tuple[str, str], dict[str, Any]] = {}

    @staticmethod
    def is_write(request: httpx.Request) -> bool:
        path = request.url.path
        return (
            request.method == "POST"
            and path.startswith(CALENDARS_PATH + "/")
            and path.endswith("/items")
        )

    def handler(self, request: httpx.Request) -> httpx.Response:
        self.requests.append(request)
        bearer = request.headers.get("Authorization", "")
        owned = CALENDARS.get(bearer)
        if owned is None:
            return httpx.Response(401, json={"error": "unauthenticated"})
        path = request.url.path
        if self.is_write(request):
            calendar_id = path[len(CALENDARS_PATH) + 1 : -len("/items")]
            if calendar_id not in owned.values():
                return httpx.Response(404, json={"error": "not found"})
            body = json.loads(request.content or b"{}")
            uid = str(body.get("uid") or f"server-uid-{len(self.items) + 1}")
            key = (calendar_id, uid)
            existed = key in self.items
            if not existed:
                self.items[key] = {
                    **body,
                    "item_id": f"item-{len(self.items) + 1}",
                    "uid": uid,
                    "calendar_id": calendar_id,
                }
            if self.write_timeouts > 0:
                self.write_timeouts -= 1
                raise httpx.ReadTimeout("no answer", request=request)
            return httpx.Response(200 if existed else 201, json=self.items[key])
        if path == DATA_CONSENTS_PATH:
            return httpx.Response(
                200,
                json={
                    "items": [
                        {"kind": "calendar", "granted": True, "changed_at": "2026-10-30T09:00:00Z"},
                        {"kind": "bookings", "granted": True},
                    ]
                },
            )
        if path == CALENDARS_PATH and request.method == "GET":
            return httpx.Response(
                200,
                json={
                    "items": [
                        {
                            "id": owned["bookings"],
                            "kind": "bookings",
                            "name": "Bookings",
                            "read_only": True,
                        },
                        {"id": owned["personal"], "kind": "personal", "name": "Personal"},
                    ],
                    "default_calendar_id": owned["personal"],
                    "sync_token": "s1",
                },
            )
        if path == "/v1/auth/me":
            return httpx.Response(200, json={"first_name": "Ann", "timezone": "Europe/London"})
        return httpx.Response(404, json={"error": "not found"})

    def backend(self) -> HttpBackend:
        client = httpx.AsyncClient(transport=httpx.MockTransport(self.handler))
        return HttpBackend(
            base_url="http://be.test",
            transport=HttpxTransport(session_factory=lambda: client),
            now=lambda: NOW,
        )

    def writes(self) -> list[httpx.Request]:
        return [r for r in self.requests if self.is_write(r)]

    def write_bodies(self) -> list[dict[str, Any]]:
        return [json.loads(r.content) for r in self.writes()]


class ReadingModel:
    """A scripted model that keeps what it was given on each call."""

    def __init__(self, responses: list[AIMessage]) -> None:
        self._responses = list(responses)
        self.seen: list[list[Any]] = []

    async def ainvoke(self, messages: Any, config: Any = None, **kwargs: Any) -> AIMessage:
        self.seen.append(list(messages))
        if self._responses:
            return self._responses.pop(0)
        return AIMessage(content="Anything else?")


def _call(args: dict[str, Any], call_id: str, name: str = WRITE) -> dict[str, Any]:
    return {"name": name, "args": args, "id": call_id, "type": "tool_call"}


def _config(principal: Principal = ALICE, thread: str = THREAD) -> RunnableConfig:
    return {"configurable": {"thread_id": thread, PRINCIPAL_CONFIG_KEY: principal}}


def _tools(backend: Any) -> dict[str, Any]:
    tools = {t.name: t for t in build_tools(backend, handle_store=InMemoryHandleStore())}
    assert WRITE in tools, f"the catalog has no {WRITE} tool yet"
    return tools


async def _invoke(
    backend: Any,
    args: dict[str, Any] = DINNER_ARGS,
    principal: Principal = ALICE,
    *,
    call_id: str = "c",
    thread: str = THREAD,
) -> str:
    """One tool call; a raise is a failure here — this is the path a write is expected to answer."""
    message = await _tools(backend)[WRITE].ainvoke(_call(args, call_id), _config(principal, thread))
    return str(message.content)


async def _attempt(
    backend: Any, args: dict[str, Any] = DINNER_ARGS, principal: Principal = ALICE
) -> str:
    """One tool call where a refusal may come back as text or as a raise — both are a refusal."""
    tool = _tools(backend)[WRITE]
    try:
        message = await tool.ainvoke(_call(args, "c"), _config(principal))
    except Exception as exc:  # a raised refusal is still a refusal; its words are what is checked
        return str(exc)
    return str(message.content)


async def _run_graph(
    backend: Any, calls: list[dict[str, Any]], config: RunnableConfig | None = None
) -> tuple[dict[str, Any], ReadingModel]:
    """One turn through the real graph: the model asks for ``calls`` in one batch, then replies."""
    _tools(backend)
    model = ReadingModel([AIMessage(content="", tool_calls=calls), AIMessage(content="Okay.")])
    graph = build_graph(backend, checkpointer=InMemorySaver(), model_factory=lambda t, tools: model)
    result = await graph.ainvoke(
        {"messages": [], "pending_confirmation": None}, config=config or _config()
    )
    return result, model


def _tool_text(messages: list[Any], call_id: str) -> str:
    found = [m for m in messages if isinstance(m, ToolMessage) and m.tool_call_id == call_id]
    assert len(found) == 1, f"tool call {call_id!r} was answered {len(found)} times"
    return str(found[0].content)


def _is_report_back(text: str) -> bool:
    """A saved write's report-back is JSON naming the title (T2, FR-021)."""
    try:
        parsed = json.loads(text)
    except ValueError:
        return False
    return isinstance(parsed, dict) and parsed.get("title") == TITLE


def _has_word(text: str, words: tuple[str, ...]) -> bool:
    """Whole words only — ``ok`` must not be found inside ``token``."""
    pattern = r"\b(" + "|".join(re.escape(w) for w in words) + r")\b"
    return re.search(pattern, text.lower()) is not None


@pytest.fixture(autouse=True)
def _pinned(pin_capability_clock: Callable[[datetime], None]) -> None:
    pin_capability_clock(NOW)


@pytest.fixture(autouse=True)
def _writable(monkeypatch: pytest.MonkeyPatch) -> Iterator[None]:
    """Read-only mode is OFF unless a test turns it on; settings are a cached singleton."""
    monkeypatch.setenv("CONCIERGE_READ_ONLY_MODE", "false")
    get_settings.cache_clear()
    yield
    get_settings.cache_clear()


def _read_only_on(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("CONCIERGE_READ_ONLY_MODE", "true")
    get_settings.cache_clear()


# --- TC-027 (FR-027) ----------------------------------------------------------------------------


async def test_tc027_fr027_a_token_listing_scopes_without_calendar_write_is_refused_before_the_backend() -> (
    None
):
    """FR-027: the token lists its scopes and ``calendar:write`` is not one — zero requests, not even
    the consent read, and the result is not a report-back."""
    fake = FakeSquoot()
    reader = Principal(
        user_id="usr_alice",
        access_token="tok-alice",
        scopes=frozenset({"calendar:read", "bookings:read", "bookings:write"}),
    )

    text = await _attempt(fake.backend(), principal=reader)

    assert fake.requests == []
    assert not _is_report_back(text), text
    assert text.strip(), "a refused write still answers"


async def test_tc027_fr027_the_scope_refusal_holds_through_the_graph_and_answers_the_call() -> None:
    """FR-027 through the real assembly: the gate runs the write inline and the refusal reaches the
    model as that call's one answer."""
    fake = FakeSquoot()
    reader = Principal(
        user_id="usr_alice", access_token="tok-alice", scopes=frozenset({"calendar:read"})
    )

    result, _ = await _run_graph(fake.backend(), [_call(DINNER_ARGS, "w1")], _config(reader))

    assert fake.requests == []
    text = _tool_text(result["messages"], "w1")
    assert text.strip() and not _is_report_back(text), text


@pytest.mark.parametrize(
    "scopes",
    [frozenset(), frozenset({"calendar:read", SCOPE})],
    ids=["no-scopes-claim", "lists-calendar-write"],
)
async def test_tc027_fr027_control_a_token_without_scopes_or_with_calendar_write_does_write(
    scopes: frozenset[str],
) -> None:
    """FR-027 control: the refusal is only for a token whose listed scopes lack the write scope. A
    token with no ``scopes[]`` (Go does not mint it yet) writes as today, and so does one that lists
    ``calendar:write``."""
    fake = FakeSquoot()
    caller = Principal(user_id="usr_alice", access_token="tok-alice", scopes=scopes)

    text = await _invoke(fake.backend(), principal=caller)

    assert len(fake.writes()) == 1
    assert _is_report_back(text), text
    assert TOOL_SCOPES.get(WRITE) == SCOPE


# --- TC-028 (FR-028, FR-029, EC-001) ------------------------------------------------------------


async def test_tc028_fr028_fr029_a_create_with_no_answer_is_retried_once_with_the_same_uid() -> (
    None
):
    """FR-028, FR-029: the first create times out (Go made it; the answer was lost). Exactly one
    retry, to the same calendar, carrying the same ``uid`` — so Go has one item, not two."""
    fake = FakeSquoot(write_timeouts=1)

    text = await _invoke(fake.backend())

    writes = fake.writes()
    assert len(writes) == 2, f"expected the create and one retry, saw {len(writes)} writes"
    first, retry = fake.write_bodies()
    assert first.get("uid"), "the create carries no uid, so Go cannot dedupe the retry"
    assert retry.get("uid") == first.get("uid")
    assert writes[0].url.path == writes[1].url.path == f"{CALENDARS_PATH}/cal-alice-personal/items"
    assert len(fake.items) == 1, "the retried create made a second item"
    assert _is_report_back(text), text


async def test_tc028_fr028_through_the_graph_the_retry_happens_inside_the_one_turn() -> None:
    """FR-028 through the real assembly: one tool call, two requests, one answer, two model calls —
    the retry is the write's own, not a second tool call the model had to make."""
    fake = FakeSquoot(write_timeouts=1)

    result, model = await _run_graph(fake.backend(), [_call(DINNER_ARGS, "w1")])

    assert len(fake.writes()) == 2
    assert len(fake.items) == 1
    assert _is_report_back(_tool_text(result["messages"], "w1"))
    assert len(model.seen) == 2


async def test_tc028_fr029_the_uid_is_the_same_for_a_replayed_call_and_differs_across_calls() -> (
    None
):
    """FR-029: the ``uid`` is derived from the thread and the tool call id, not drawn at random — so
    a replay of the same call (LangGraph replays nodes) dedupes, while a genuinely new call, or the
    same call id in another conversation, is a new item."""
    fake = FakeSquoot()
    backend = fake.backend()

    await _invoke(backend, call_id="c1", thread=THREAD)
    await _invoke(backend, call_id="c1", thread=THREAD)  # the same call, replayed
    await _invoke(backend, call_id="c2", thread=THREAD)  # a new call in the same conversation
    await _invoke(backend, call_id="c1", thread="usr_alice:other")  # the same id elsewhere

    uids = [b.get("uid") for b in fake.write_bodies()]
    assert all(uids), f"a create went out with no uid: {uids!r}"
    assert uids[0] == uids[1]
    assert len({uids[0], uids[2], uids[3]}) == 3
    assert len(fake.items) == 3


async def test_tc028_fr028_a_create_that_is_answered_is_never_retried() -> None:
    """FR-028 control: the retry is for silence only — an answered create is one request."""
    fake = FakeSquoot()

    await _invoke(fake.backend())

    assert len(fake.writes()) == 1


# --- TC-029 (FR-030, EC-004) --------------------------------------------------------------------


async def test_tc029_fr030_two_silences_end_in_the_could_not_confirm_sentence() -> None:
    """FR-030: the create and its one retry both time out — two requests, never a third, and the
    caller is told the change could not be confirmed and to check their calendar."""
    fake = FakeSquoot(write_timeouts=2)

    text = await _invoke(fake.backend())

    assert len(fake.writes()) == 2, f"expected exactly one retry, saw {len(fake.writes())} writes"
    lowered = text.lower()
    assert "confirm" in lowered, text
    assert "check" in lowered and "calendar" in lowered, text
    assert not _is_report_back(text), "an unconfirmed write is not reported as saved"
    for claim_of_nothing in ("nothing came of it", "was not added", "wasn't added", "not saved"):
        assert claim_of_nothing not in lowered, text


async def test_tc029_fr030_the_sentence_is_fixed_whatever_the_item() -> None:
    """FR-030: a fixed sentence — the same words for any item, so none of the item is in it."""
    first = FakeSquoot(write_timeouts=2)
    second = FakeSquoot(write_timeouts=2)
    other = {**DINNER_ARGS, "title": "Pay rent", "notes": None, "location": None}

    a = await _invoke(first.backend())
    b = await _invoke(second.backend(), other)

    assert a == b
    assert len(first.writes()) == len(second.writes()) == 2


async def test_tc029_fr030_through_the_graph_the_model_is_given_the_could_not_confirm_result() -> (
    None
):
    """FR-030 through the real assembly: the sentence is the call's one answer, written from."""
    fake = FakeSquoot(write_timeouts=2)

    result, model = await _run_graph(fake.backend(), [_call(DINNER_ARGS, "w1")])

    text = _tool_text(result["messages"], "w1")
    assert len(fake.writes()) == 2
    assert "confirm" in text.lower() and "calendar" in text.lower(), text
    assert any(isinstance(m, ToolMessage) and m.content == text for m in model.seen[-1]), (
        "the reply was not written from the could-not-confirm result"
    )


# --- TC-049 (FR-045, EC-018) --------------------------------------------------------------------


async def test_tc049_fr045_a_write_cut_off_before_its_answer_is_outcome_unknown_next_turn() -> None:
    """FR-045, EC-018: the run stopped after the model asked for the calendar write and before any
    answer was recorded. On the next turn the history is repaired, and the write's tool result says
    the outcome is unknown — never that nothing came of it."""
    fake = FakeSquoot()
    backend = fake.backend()
    model = ReadingModel([AIMessage(content="I can't be sure it went in; please check.")])
    graph = build_graph(backend, checkpointer=InMemorySaver(), model_factory=lambda t, tools: model)
    config = _config()
    # The checkpoint a cut-off run leaves: the model's write call, and no answer to it.
    await graph.aupdate_state(
        config,
        {
            "messages": [
                HumanMessage(content="Put dinner with Sam in tomorrow at seven."),
                AIMessage(content="", tool_calls=[_call(DINNER_ARGS, "w-cut")]),
            ],
            "pending_confirmation": None,
        },
        as_node="agent",
    )

    await graph.ainvoke(
        {"messages": [HumanMessage(content="Did that go in?")], "pending_confirmation": None},
        config=config,
    )

    assert model.seen, "the next turn never reached the model"
    text = _tool_text(model.seen[0], "w-cut")  # the repair reached this call: it has one answer
    lowered = text.lower()
    assert "nothing came of it" not in lowered, text
    assert "unknown" in lowered, text
    for claim_of_nothing in ("was not made", "wasn't made", "not added", "not saved"):
        assert claim_of_nothing not in lowered, text


# --- TC-052 (FR-048) ----------------------------------------------------------------------------


async def test_tc052_fr048_read_only_mode_sends_no_calendar_write_and_says_so_plainly(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """FR-048: with read-only mode on, zero write requests, and a plain sentence about calendar
    changes — not the booking wording, not JSON, not a report-back."""
    _read_only_on(monkeypatch)
    fake = FakeSquoot()

    text = await _attempt(fake.backend())

    assert fake.writes() == []
    lowered = text.lower()
    assert text.strip(), "the refusal has no words"
    assert "calendar" in lowered, text
    assert "booking" not in lowered, f"the read-only refusal names bookings: {text!r}"
    assert not text.lstrip().startswith(("{", "[")), text
    assert not _is_report_back(text)


async def test_tc052_fr048_read_only_through_the_graph_answers_the_call_and_writes_nothing(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """FR-048 through the real assembly: the refusal is the call's one answer, nothing is sent."""
    _read_only_on(monkeypatch)
    fake = FakeSquoot()

    result, _ = await _run_graph(fake.backend(), [_call(DINNER_ARGS, "w1")])

    assert fake.writes() == []
    text = _tool_text(result["messages"], "w1")
    assert "calendar" in text.lower() and "booking" not in text.lower(), text


@pytest.mark.parametrize("kind", ["event", "task", "reminder"])
async def test_tc052_fr048_every_kind_of_calendar_write_is_refused_in_read_only_mode(
    monkeypatch: pytest.MonkeyPatch, kind: str
) -> None:
    """FR-048: every calendar write, not only events; and the kill switch is read at call time."""
    fake = FakeSquoot()
    backend = fake.backend()
    args = {**DINNER_ARGS, "kind": kind}
    if kind != "event":
        args = {k: v for k, v in args.items() if k not in ("start", "end")} | {"due": "17:00"}

    _read_only_on(monkeypatch)
    await _attempt(backend, args)
    assert fake.writes() == []

    # Control: the same write, read-only switched back off, does go out — the absence was the mode.
    monkeypatch.setenv("CONCIERGE_READ_ONLY_MODE", "false")
    get_settings.cache_clear()
    await _invoke(backend, args)
    assert len(fake.writes()) == 1


# --- TC-053 (FR-049) ----------------------------------------------------------------------------


def _write_lines(caplog: pytest.LogCaptureFixture) -> list[str]:
    """The ``concierge.*`` log lines that name the calendar write scope."""
    return [
        r.getMessage()
        for r in caplog.records
        if r.name.startswith("concierge") and SCOPE in r.getMessage()
    ]


def _leaks(caplog: pytest.LogCaptureFixture) -> list[str]:
    """Any item text found anywhere in any ``concierge.*`` record: message, args or extras."""
    found = []
    for record in caplog.records:
        if not record.name.startswith("concierge"):
            continue
        haystack = record.getMessage() + " " + repr(vars(record))
        found += [needle for needle in PRIVATE_TEXT if needle in haystack]
    return sorted(set(found))


async def test_tc053_fr049_a_saved_write_logs_one_line_with_operation_scope_and_outcome(
    caplog: pytest.LogCaptureFixture,
) -> None:
    """FR-049: one saved write, one line: operation, scope, outcome — and none of its words."""
    caplog.set_level(logging.DEBUG, logger="concierge")
    fake = FakeSquoot()

    await _invoke(fake.backend())

    assert len(fake.writes()) == 1  # the attempt really happened
    lines = _write_lines(caplog)
    assert len(lines) == 1, f"expected one write log line, got {lines!r}"
    (line,) = lines
    assert WRITE in line, line
    assert _has_word(line, ("ok", "saved", "created")), line
    assert _leaks(caplog) == []


@pytest.mark.parametrize(
    ("scenario", "outcome_words"),
    [
        ("scope", ("refused", "denied")),
        ("read_only", ("refused", "denied", "read-only", "read_only")),
        ("silence", ("unknown", "timeout")),
    ],
)
async def test_tc053_fr049_each_outcome_is_logged_by_name_with_no_item_text(
    caplog: pytest.LogCaptureFixture,
    monkeypatch: pytest.MonkeyPatch,
    scenario: str,
    outcome_words: tuple[str, ...],
) -> None:
    """FR-049: a refused write and an unconfirmed write are attempts too — each leaves a line with
    the operation, the scope and its own outcome, and the item's title, notes and location are in
    no record at all."""
    caplog.set_level(logging.DEBUG, logger="concierge")
    fake = FakeSquoot(write_timeouts=2 if scenario == "silence" else 0)
    principal = ALICE
    if scenario == "scope":
        principal = Principal(
            user_id="usr_alice", access_token="tok-alice", scopes=frozenset({"calendar:read"})
        )
    if scenario == "read_only":
        _read_only_on(monkeypatch)

    await _attempt(fake.backend(), principal=principal)

    lines = _write_lines(caplog)
    assert lines, f"no log line names the {SCOPE} attempt ({scenario})"
    assert all(WRITE in line for line in lines), lines
    assert _has_word(lines[-1], outcome_words), lines
    assert not _has_word(lines[-1], ("ok", "saved", "created")), lines
    assert _leaks(caplog) == []


# --- TC-039 (INV-006) ---------------------------------------------------------------------------


def _bearer_by_calendar(fake: FakeSquoot) -> list[tuple[str, str]]:
    return [(r.headers["Authorization"], r.url.path) for r in fake.writes()]


async def test_tc039_inv006_each_callers_write_carries_only_their_own_token() -> None:
    """INV-006: Alice, Bob, Alice on one shared backend — every request carries its own caller's
    bearer, each write lands in that caller's own calendar, and no user id is sent."""
    fake = FakeSquoot()
    backend = fake.backend()
    turns = [(ALICE, "a1"), (BOB, "b1"), (ALICE, "a2")]

    for caller, call_id in turns:
        await _invoke(backend, principal=caller, call_id=call_id, thread=f"{caller.user_id}:t")

    assert _bearer_by_calendar(fake) == [
        ("Bearer tok-alice", f"{CALENDARS_PATH}/cal-alice-personal/items"),
        ("Bearer tok-bob", f"{CALENDARS_PATH}/cal-bob-personal/items"),
        ("Bearer tok-alice", f"{CALENDARS_PATH}/cal-alice-personal/items"),
    ]
    for request in fake.requests:
        assert request.headers["Authorization"] in ("Bearer tok-alice", "Bearer tok-bob")
        assert "usr_alice" not in str(request.url) and "usr_bob" not in str(request.url)
        assert b"usr_" not in request.content and b"tok-" not in request.content


async def test_tc039_inv006_two_callers_writing_at_once_never_borrow_each_others_token() -> None:
    """INV-006 under concurrency: writes interleaved on one backend (a sync fake cannot show a
    race). Each caller's requests — consent read, calendar list, create — carry only their bearer,
    and each create lands in that caller's calendar."""
    fake = FakeSquoot()
    backend = fake.backend()
    tools = _tools(backend)

    async def write(caller: Principal, call_id: str) -> None:
        config = _config(caller, f"{caller.user_id}:t")
        await tools[WRITE].ainvoke(_call(DINNER_ARGS, call_id), config)

    await asyncio.gather(write(ALICE, "a1"), write(BOB, "b1"), write(ALICE, "a2"), write(BOB, "b2"))

    writes = _bearer_by_calendar(fake)
    assert len(writes) == 4
    assert sorted(writes) == sorted(
        [
            ("Bearer tok-alice", f"{CALENDARS_PATH}/cal-alice-personal/items"),
            ("Bearer tok-alice", f"{CALENDARS_PATH}/cal-alice-personal/items"),
            ("Bearer tok-bob", f"{CALENDARS_PATH}/cal-bob-personal/items"),
            ("Bearer tok-bob", f"{CALENDARS_PATH}/cal-bob-personal/items"),
        ]
    )
    # Every create landed in a calendar owned by the bearer that asked for it.
    owners = {cal: bearer for bearer, cals in CALENDARS.items() for cal in cals.values()}
    for request in fake.writes():
        calendar_id = request.url.path[len(CALENDARS_PATH) + 1 : -len("/items")]
        assert owners[calendar_id] == request.headers["Authorization"]
    # No request of either caller was refused as unauthenticated (a missing or foreign bearer).
    assert all(r.headers.get("Authorization") in CALENDARS for r in fake.requests)
