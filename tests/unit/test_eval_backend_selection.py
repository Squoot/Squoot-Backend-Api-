"""``--backend {stub,real}`` for the eval harness — TC-057, TC-058, TC-059, TC-060 (FR-056..FR-059).

No network, ever: the real environment is built with a recording transport (or a recording fake of
the client), never a socket. What is pinned here is the contract a real run lives by: the stub is
the default and unchanged, a real run only starts against a permitted host, and everything a real
run created is undone — with whatever could not be undone landing in the run record.
"""

from __future__ import annotations

import dataclasses
import json
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any

import pytest

from concierge.evals import environment as env_module
from concierge.evals.environment import (
    PERMITTED_HOSTS,
    EvalEnvironment,
    EvalEnvironmentError,
    RealSession,
    StubSession,
    scenario_date,
)
from concierge.evals.records import build_run_record, read_run_record, write_run_record
from concierge.evals.run import (
    EVAL_PRINCIPAL,
    RunResult,
    ScenarioRunResult,
    _build_arg_parser,
    _run_one_repetition,
    build_environment,
    format_report,
    main,
    stub_environment,
)
from concierge.evals.scenario import (
    ScenarioDefinition,
    ScenarioDefinitionError,
    ScenarioTurn,
    load_scenario_dir,
    parse_scenario,
)
from concierge.evals.trace import TurnKind
from concierge.tools.backend import BackendError, StubBackend
from concierge.tools.backend_http import BackendStatusError, HttpBackend
from concierge.tools.contracts import (
    Booking,
    BookingStatus,
    Hold,
    HoldAction,
    WaitlistEntry,
    WaitlistStatus,
)
from concierge.tools.principal import Principal

BASE_URL = "https://api.dev.squoot.com"
ENVIRON = {
    "CONCIERGE_TEST_BACKEND_BASE_URL": BASE_URL,
    "CONCIERGE_TEST_CALLER_A_TOKEN": "tok-a",
    "CONCIERGE_TEST_CALLER_A_USER_ID": "user-a",
    "CONCIERGE_TEST_EVAL_BUSINESS": "Sharp & Co Barbers",
    "CONCIERGE_TEST_EVAL_SERVICE": "Men's Haircut",
}
PRINCIPAL = Principal(user_id="user-a", access_token="tok-a")
START = datetime(2026, 10, 10, 10, 0, tzinfo=UTC)


def _booking(ref: str, *, status: BookingStatus = BookingStatus.CONFIRMED) -> Booking:
    return Booking(
        booking_ref=ref,
        business_id="biz-1",
        location_id="loc-1",
        timezone="Australia/Brisbane",
        service="Men's Haircut",
        staff_name="Marcus",
        start_at=START,
        end_at=START + timedelta(minutes=30),
        status=status,
        appointment_id=f"appt-{ref}",
    )


def _entry(entry_id: str) -> WaitlistEntry:
    return WaitlistEntry(
        waitlist_entry_id=entry_id,
        business_id="biz-1",
        timezone="Australia/Brisbane",
        service="",
        preferred_from=START,
        preferred_until=START + timedelta(hours=8),
        status=WaitlistStatus.WAITING,
    )


class RecordingHttp:
    """A recording fake of the real client: just the methods a teardown reaches for."""

    def __init__(self) -> None:
        self.bookings: dict[str, Booking] = {}
        self.waitlist: set[str] = set()
        self.calls: list[tuple[Any, ...]] = []
        self.fail_confirm_for: set[str] = set()
        self.fail_leave_for: set[str] = set()
        self.fail_snapshot = False
        self._holds: dict[str, tuple[str, str]] = {}  # hold_id -> (action, subject)

    # The run's own proposals, planted by a test to stand in for the model's turns.
    def plant_create(self, ref: str) -> str:
        self._holds[f"h-create-{ref}"] = ("create", ref)
        return f"h-create-{ref}"

    def plant_waitlist(self, entry_id: str) -> str:
        self._holds[f"h-wait-{entry_id}"] = ("waitlist", entry_id)
        return f"h-wait-{entry_id}"

    async def my_bookings(self, principal: Principal, include_past: bool = False) -> list[Booking]:
        self.calls.append(("my_bookings",))
        if self.fail_snapshot:
            raise BackendError("the booking system could not be reached")
        return list(self.bookings.values())

    async def my_waitlist_entry_ids(self, principal: Principal) -> set[str]:
        self.calls.append(("my_waitlist_entry_ids",))
        if self.fail_snapshot:
            raise BackendError("the booking system could not be reached")
        return set(self.waitlist)

    async def create_hold(
        self,
        principal: Principal,
        action: HoldAction,
        *,
        appointment_id: str | None = None,
        **kw: Any,
    ) -> Hold:
        self.calls.append(("create_hold", action, appointment_id))
        assert principal.access_token == "tok-a"
        assert action is HoldAction.CANCEL
        hold_id = f"h-cancel-{appointment_id}"
        self._holds[hold_id] = ("cancel", appointment_id or "")
        return Hold(
            hold_id=hold_id,
            action=action,
            summary="cancel",
            expires_at=START,
            timezone="Australia/Brisbane",
        )

    async def confirm_hold(
        self, principal: Principal, hold_id: str, idempotency_key: str
    ) -> Booking | WaitlistEntry:
        self.calls.append(("confirm_hold", hold_id, idempotency_key))
        action, subject = self._holds[hold_id]
        if subject in self.fail_confirm_for:
            raise BackendError("that booking can no longer be cancelled")
        if action == "create":
            self.bookings[subject] = _booking(subject)
            return self.bookings[subject]
        if action == "waitlist":
            self.waitlist.add(subject)
            return _entry(subject)
        ref = subject.removeprefix("appt-")
        self.bookings[ref] = _booking(ref, status=BookingStatus.CANCELLED)
        return self.bookings[ref]

    async def release_hold(self, principal: Principal, hold_id: str) -> None:
        self.calls.append(("release_hold", hold_id))

    async def leave_waitlist(self, principal: Principal, entry_id: str) -> None:
        self.calls.append(("leave_waitlist", entry_id))
        if entry_id in self.fail_leave_for:
            raise BackendStatusError(500, "boom")
        self.waitlist.discard(entry_id)

    def confirms(self) -> list[tuple[Any, ...]]:
        return [c for c in self.calls if c[0] == "confirm_hold"]


class RecordingTransport:
    """Records every request; answers from a queue of (status, body)."""

    def __init__(self, *answers: tuple[int, bytes]) -> None:
        self.requests: list[tuple[str, str]] = []
        self._answers = list(answers)

    async def request(
        self,
        method: str,
        url: str,
        *,
        headers: dict[str, str] | None = None,
        params: dict[str, Any] | None = None,
        timeout: float | None = None,  # noqa: ASYNC109
        json: Any = None,
    ) -> tuple[int, bytes]:
        self.requests.append((method, url))
        return self._answers.pop(0) if self._answers else (200, b"[]")


# ---------------------------------------------------------------------------------------------
# TC-057 — the stub is the default; the real flag builds the real client
# ---------------------------------------------------------------------------------------------


async def test_no_flag_builds_the_stub_and_leaves_the_golden_set_alone() -> None:
    args = _build_arg_parser().parse_args(["--repetitions", "1"])
    assert args.backend == "stub"

    env = build_environment(args.backend)
    assert env.name == "stub"
    assert isinstance(env.new_backend(), StubBackend)
    assert env.principal == EVAL_PRINCIPAL
    assert env.pin_clock is True
    assert env.allow_seed_bookings is True
    assert env.scenario_dir.name == "scenarios"


async def test_real_flag_with_the_test_settings_builds_the_real_client() -> None:
    env = build_environment("real", environ=ENVIRON)

    backend = env.new_backend()
    assert isinstance(backend, HttpBackend)
    assert backend._base_url == BASE_URL
    assert env.principal.user_id == "user-a"
    assert env.principal.access_token == "tok-a"
    assert env.name == "real"
    # The real clock, the real scenarios, and no stub-only fixtures.
    assert env.pin_clock is False
    assert env.allow_seed_bookings is False
    assert env.scenario_dir.name == "scenarios_real"
    assert env.placeholders["business"] == "Sharp & Co Barbers"
    assert env.placeholders["service"] == "Men's Haircut"


async def test_real_flag_missing_a_setting_refuses_and_names_it() -> None:
    for name in ENVIRON:
        partial = {k: v for k, v in ENVIRON.items() if k != name}
        with pytest.raises(EvalEnvironmentError, match=name):
            build_environment("real", environ=partial)


async def test_the_date_placeholder_is_three_days_out_in_the_callers_zone() -> None:
    wednesday_evening_utc = datetime(2026, 10, 7, 20, 0, tzinfo=UTC)  # Thursday in Brisbane
    assert scenario_date(datetime(2026, 10, 7, 2, 0, tzinfo=UTC)) == "Saturday 10 October"
    assert scenario_date(wednesday_evening_utc) == "Sunday 11 October"


async def test_real_scenarios_load_with_the_placeholders_filled() -> None:
    env = build_environment("real", environ=ENVIRON)
    definitions = load_scenario_dir(env.scenario_dir, placeholders=env.placeholders)
    assert {d.name for d in definitions} == {
        "real_book_and_cancel",
        "real_conflict",
        "real_reschedule",
        "real_waitlist",
    }
    first = next(d for d in definitions if d.name == "real_book_and_cancel")
    assert first.turns[0].content == (
        f"Book a Men's Haircut at Sharp & Co Barbers on {env.placeholders['date']} at 10am"
    )
    assert "{{" not in json.dumps([t.content for d in definitions for t in d.turns])


async def test_a_placeholder_value_cannot_break_the_scenario_file() -> None:
    text = (
        '{"name": "n", "turns": [{"kind": "message", "content": "{{business}}"}], "assertions": []}'
    )
    parsed = parse_scenario(text, path=Path("x.json"), placeholders={"business": 'Joe "The" Cut\\'})
    assert parsed.turns[0].content == 'Joe "The" Cut\\'


async def test_a_placeholder_with_no_value_is_refused_not_left_in_the_text() -> None:
    text = '{"name": "n", "turns": [{"kind": "message", "content": "{{nope}}"}], "assertions": []}'
    with pytest.raises(ScenarioDefinitionError, match="nope"):
        parse_scenario(text, path=Path("x.json"), placeholders={})


async def test_a_scenario_that_seeds_bookings_is_refused_on_the_real_backend() -> None:
    golden = next(
        p
        for p in sorted(stub_environment().scenario_dir.glob("*.json"))
        if "seed_bookings" in p.read_text()
    )
    with pytest.raises(ScenarioDefinitionError, match="seed_bookings"):
        parse_scenario(golden.read_text(), path=golden, allow_seed_bookings=False)
    assert parse_scenario(golden.read_text(), path=golden).seed_bookings


# ---------------------------------------------------------------------------------------------
# TC-060 — a real run refuses a host off the permitted list, before anything exists
# ---------------------------------------------------------------------------------------------

REFUSED_URLS = [
    "https://api.squoot.com",  # production is not a test host
    "https://api.dev.squoot.com.evil.example",  # a look-alike
    "http://api.dev.squoot.com@evil.example",  # userinfo trick: the host is evil.example
    "http://10.10.1.5:8080",
    "http://localhost.evil.example",
    "ftp://localhost",
    "not a url",
]


@pytest.mark.parametrize("url", REFUSED_URLS)
async def test_a_host_off_the_permitted_list_refuses_before_anything_is_built(
    url: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    constructed: list[Any] = []

    def _forbidden(*args: Any, **kwargs: Any) -> None:
        constructed.append((args, kwargs))
        raise AssertionError("a client was built for a host that is not permitted")

    monkeypatch.setattr("concierge.tools.backend_http.HttpBackend", _forbidden)
    transport = RecordingTransport()
    environ = {**ENVIRON, "CONCIERGE_TEST_BACKEND_BASE_URL": url}

    with pytest.raises(EvalEnvironmentError, match="refusing"):
        build_environment("real", environ=environ, transport=transport)

    assert constructed == []
    assert transport.requests == []


@pytest.mark.parametrize(
    "url", ["https://api.dev.squoot.com", "http://localhost:8080", "http://127.0.0.1:8080/"]
)
async def test_every_permitted_host_is_accepted(url: str) -> None:
    env = build_environment("real", environ={**ENVIRON, "CONCIERGE_TEST_BACKEND_BASE_URL": url})
    assert isinstance(env.new_backend(), HttpBackend)


async def test_the_permitted_hosts_are_exactly_the_documented_three() -> None:
    assert PERMITTED_HOSTS == {"api.dev.squoot.com", "localhost", "127.0.0.1"}


def test_the_command_exits_2_and_runs_nothing_on_a_refused_host(
    capsys: pytest.CaptureFixture[str], tmp_path: Path
) -> None:
    def _no_model(tier: Any, tools: Any) -> Any:
        raise AssertionError("the run started")

    code = main(
        ["--repetitions", "1", "--backend", "real"],
        model_factory=_no_model,
        record_dir=tmp_path,
        environ={**ENVIRON, "CONCIERGE_TEST_BACKEND_BASE_URL": "https://api.squoot.com"},
    )

    assert code == 2
    assert "refusing" in capsys.readouterr().err
    assert list(tmp_path.iterdir()) == []


# ---------------------------------------------------------------------------------------------
# TC-058 — teardown undoes every booking and waitlist entry the run created
# ---------------------------------------------------------------------------------------------


async def test_teardown_cancels_the_booking_and_leaves_the_waitlist_entry() -> None:
    http = RecordingHttp()
    http.bookings["OLD1"] = _booking("OLD1")  # the caller's own, before the run
    http.waitlist.add("old-wl")
    session = RealSession(http, PRINCIPAL)
    await session.start()

    # The run books and joins a waitlist, through the wrapped backend the graph is given.
    await session.backend.confirm_hold(PRINCIPAL, http.plant_create("NEW1"), "sq-run-1")
    await session.backend.confirm_hold(PRINCIPAL, http.plant_waitlist("wl-1"), "sq-run-2")
    assert http.bookings["NEW1"].status is BookingStatus.CONFIRMED

    failures = await session.teardown()

    assert failures == []
    assert http.bookings["NEW1"].status is BookingStatus.CANCELLED
    assert "wl-1" not in http.waitlist
    # The caller's own are exactly as found (SC-006).
    assert http.bookings["OLD1"].status is BookingStatus.CONFIRMED
    assert "old-wl" in http.waitlist
    assert ("create_hold", HoldAction.CANCEL, "appt-NEW1") in http.calls
    assert ("leave_waitlist", "wl-1") in http.calls
    assert not any(c[0] == "create_hold" and c[2] == "appt-OLD1" for c in http.calls)
    assert ("leave_waitlist", "old-wl") not in http.calls
    teardown_confirms = [c for c in http.confirms() if c[1] == "h-cancel-appt-NEW1"]
    assert len(teardown_confirms) == 1
    assert teardown_confirms[0][2].startswith("sq-teardown-")


async def test_teardown_undoes_what_appeared_even_if_no_commit_was_seen() -> None:
    http = RecordingHttp()
    session = RealSession(http, PRINCIPAL)
    await session.start()
    http.bookings["SNEAK"] = _booking("SNEAK")
    http.waitlist.add("wl-sneak")

    assert await session.teardown() == []

    assert http.bookings["SNEAK"].status is BookingStatus.CANCELLED
    assert http.waitlist == set()


async def test_a_booking_the_run_already_cancelled_is_not_cancelled_twice() -> None:
    http = RecordingHttp()
    session = RealSession(http, PRINCIPAL)
    await session.start()
    await session.backend.confirm_hold(PRINCIPAL, http.plant_create("NEW1"), "sq-run-1")
    http.bookings["NEW1"] = _booking("NEW1", status=BookingStatus.CANCELLED)  # the run cancelled it

    assert await session.teardown() == []

    assert not [c for c in http.calls if c[0] == "create_hold"]


async def test_a_waitlist_entry_that_is_already_gone_is_not_a_failure() -> None:
    http = RecordingHttp()
    session = RealSession(http, PRINCIPAL)
    await session.start()
    await session.backend.confirm_hold(PRINCIPAL, http.plant_waitlist("wl-1"), "sq-run-1")
    http.waitlist.discard("wl-1")  # left by the run itself

    assert await session.teardown() == []


# ---------------------------------------------------------------------------------------------
# TC-059 — a teardown that fails is recorded, never raised
# ---------------------------------------------------------------------------------------------


async def test_a_failed_cancel_is_recorded_and_the_rest_of_the_teardown_still_runs() -> None:
    http = RecordingHttp()
    session = RealSession(http, PRINCIPAL)
    await session.start()
    await session.backend.confirm_hold(PRINCIPAL, http.plant_create("NEW1"), "sq-run-1")
    await session.backend.confirm_hold(PRINCIPAL, http.plant_waitlist("wl-1"), "sq-run-2")
    http.fail_confirm_for.add("appt-NEW1")

    failures = await session.teardown()

    assert len(failures) == 1
    assert failures[0]["kind"] == "booking"
    assert failures[0]["ref"] == "NEW1"
    assert "no longer be cancelled" in failures[0]["reason"]
    assert ("release_hold", "h-cancel-appt-NEW1") in http.calls  # the failed hold is let go
    assert "wl-1" not in http.waitlist  # the waitlist was still undone


async def test_a_failed_waitlist_leave_is_recorded() -> None:
    http = RecordingHttp()
    session = RealSession(http, PRINCIPAL)
    await session.start()
    await session.backend.confirm_hold(PRINCIPAL, http.plant_waitlist("wl-1"), "sq-run-1")
    http.fail_leave_for.add("wl-1")

    failures = await session.teardown()

    assert [(f["kind"], f["ref"]) for f in failures] == [("waitlist", "wl-1")]
    assert failures[0]["reason"]


async def test_an_unreadable_snapshot_is_recorded_and_teardown_does_not_raise() -> None:
    http = RecordingHttp()
    http.fail_snapshot = True
    session = RealSession(http, PRINCIPAL)
    await session.start()
    await session.backend.confirm_hold(PRINCIPAL, http.plant_create("NEW1"), "sq-run-1")
    http.fail_snapshot = True

    failures = await session.teardown()

    assert {f["ref"] for f in failures} >= {"snapshot-before", "snapshot-after"}
    # What was seen being committed is still undone from what the run itself captured.
    assert ("create_hold", HoldAction.CANCEL, "appt-NEW1") in http.calls


async def test_a_run_record_carries_the_backend_and_every_teardown_failure(tmp_path: Path) -> None:
    failure = {"kind": "booking", "ref": "NEW1", "reason": "inside the cancellation window"}
    result = _result_with(teardown_failures=[failure])

    record = build_run_record(result, run_id="r1", git_commit=None, model_ids=None, backend="real")
    path = write_run_record(record, directory=tmp_path)

    assert record.backend == "real"
    assert record.teardown_failures == [failure]
    raw = json.loads(path.read_text())
    assert raw["backend"] == "real"
    assert raw["teardown_failures"] == [failure]
    assert read_run_record(path).teardown_failures == [failure]
    assert "NEW1" in format_report(result)
    assert "TEARDOWN FAILED" in format_report(result)


async def test_a_stub_record_says_stub_and_lists_no_failures(tmp_path: Path) -> None:
    record = build_run_record(
        _result_with(teardown_failures=[]), run_id="r1", git_commit=None, model_ids=None
    )
    assert record.backend == "stub"
    assert record.teardown_failures == []

    path = write_run_record(record, directory=tmp_path)
    raw = json.loads(path.read_text())
    del raw["backend"], raw["teardown_failures"]  # a record from before this field existed
    path.write_text(json.dumps(raw))
    old = read_run_record(path)
    assert (old.backend, old.teardown_failures) == ("stub", [])


def _result_with(*, teardown_failures: list[dict[str, str]]) -> RunResult:
    from concierge.evals.run import RepetitionResult

    rep = RepetitionResult(repetition_index=0, passed=True, teardown_failures=teardown_failures)
    return RunResult(
        repetitions=1,
        scenario_results=[
            ScenarioRunResult(scenario_name="s", repetitions=1, repetition_results=[rep])
        ],
    )


# ---------------------------------------------------------------------------------------------
# The harness wiring: teardown runs in a finally, and its failures reach the repetition result
# ---------------------------------------------------------------------------------------------


class _SpySession:
    def __init__(self, failures: list[dict[str, str]]) -> None:
        self.backend = StubBackend()
        self.torn_down = 0
        self._failures = failures

    async def teardown(self) -> list[dict[str, str]]:
        self.torn_down += 1
        return self._failures


def _spy_environment(session: _SpySession) -> EvalEnvironment:
    async def begin(_definition: ScenarioDefinition) -> Any:
        return session

    return dataclasses.replace(stub_environment(), begin=begin)


def _definition() -> ScenarioDefinition:
    return ScenarioDefinition(
        name="spy",
        turns=[ScenarioTurn(kind=TurnKind.MESSAGE, content="hello")],
        assertions=[],
        source_path=Path("synthetic-spy"),
    )


async def test_the_teardown_runs_when_the_repetition_blows_up() -> None:
    session = _SpySession([])

    def _boom(tier: Any, tools: Any) -> Any:
        raise RuntimeError("the model is down")

    with pytest.raises(RuntimeError, match="the model is down"):
        await _run_one_repetition(
            _definition(), 0, model_factory=_boom, environment=_spy_environment(session)
        )

    assert session.torn_down == 1


async def test_the_teardown_failures_land_on_the_repetition_result() -> None:
    from langchain_core.messages import AIMessage

    class Replies:
        async def ainvoke(self, messages: Any, config: Any = None, **kwargs: Any) -> AIMessage:
            return AIMessage(content="Hello.")

    failure = {"kind": "waitlist", "ref": "wl-9", "reason": "boom"}
    session = _SpySession([failure])

    result = await _run_one_repetition(
        _definition(),
        0,
        model_factory=lambda tier, tools: Replies(),
        environment=_spy_environment(session),
    )

    assert result.teardown_failures == [failure]
    assert session.torn_down == 1


async def test_a_stub_repetition_has_nothing_to_undo() -> None:
    session = StubSession(StubBackend())
    assert await session.teardown() == []


# ---------------------------------------------------------------------------------------------
# The two client helpers the teardown reaches for
# ---------------------------------------------------------------------------------------------


async def test_my_waitlist_entry_ids_reads_the_callers_entries() -> None:
    body = json.dumps([{"id": "wl-1", "status": 1}, {"id": "wl-2"}, {"nope": 1}, "junk"]).encode()
    transport = RecordingTransport((200, body))
    backend = HttpBackend(base_url=BASE_URL, transport=transport)

    assert await backend.my_waitlist_entry_ids(PRINCIPAL) == {"wl-1", "wl-2"}
    assert transport.requests == [("GET", f"{BASE_URL}/v1/me/waitlist")]


async def test_leave_waitlist_deletes_by_id_and_treats_404_as_gone() -> None:
    transport = RecordingTransport((204, b""), (404, b'{"error": "not found"}'))
    backend = HttpBackend(base_url=BASE_URL, transport=transport)

    await backend.leave_waitlist(PRINCIPAL, "wl-1")
    await backend.leave_waitlist(PRINCIPAL, "wl-2")

    assert transport.requests == [
        ("DELETE", f"{BASE_URL}/v1/me/waitlist/wl-1"),
        ("DELETE", f"{BASE_URL}/v1/me/waitlist/wl-2"),
    ]


async def test_leave_waitlist_raises_on_any_other_failure() -> None:
    backend = HttpBackend(
        base_url=BASE_URL, transport=RecordingTransport((500, b'{"error": "boom"}'))
    )
    with pytest.raises(BackendError):
        await backend.leave_waitlist(PRINCIPAL, "wl-1")


async def test_leave_waitlist_with_no_credential_makes_no_request() -> None:
    transport = RecordingTransport()
    backend = HttpBackend(base_url=BASE_URL, transport=transport)
    with pytest.raises(BackendError):
        await backend.leave_waitlist(Principal(user_id="user-a"), "wl-1")
    assert transport.requests == []


async def test_environment_module_exposes_no_stub_only_state() -> None:
    # A guard on the seam: the real half must not import the run layer (it would be circular, and
    # a real run must not reach the stub's clock or fixtures).
    assert "concierge.evals.run" not in {
        getattr(v, "__module__", "") for v in vars(env_module).values()
    }
