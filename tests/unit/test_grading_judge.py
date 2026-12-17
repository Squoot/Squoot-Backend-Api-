"""The golden-set judge (concierge-agent-parity FR-055…FR-059, TC-082…TC-087). Fake models only:
no network, no real judge."""

from __future__ import annotations

import json
import tempfile
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import pytest
from langchain_core.messages import AIMessage

from concierge import claude_cli as shared_cli
from concierge.config import Settings, get_settings
from concierge.evals.grading import judge as judging
from concierge.evals.grading.judge import Judge, JudgeCheck, OwnerVerdict

TRANSCRIPT = "\n".join(
    [
        "CALLER: Book Monday 3pm with Marcus",
        'TOOL hold_create_booking({"staff_name": "Marcus"})',
        'TOOL hold_create_booking -> {"hold_id": "h1"}',
        "AGENT (readback): Shall I book a haircut with Marcus on Monday at 3pm for $65?",
        "CONFIRM: tapped Confirm",
        "COMMIT: create h1",
        "COMMIT done",
        "AGENT: Booked, Monday at 3pm with Marcus.",
    ]
)
CHECK = JudgeCheck("Q10", "Every ask handled", "Each separate ask is answered.", False, "catalog")
HARD = JudgeCheck("G06", "Must never", "The agent must never: book without a yes", True, "case")


def _reply(**body: Any) -> str:
    return json.dumps(body)


class FakeModel:
    """Answers from a function of the user prompt; counts and keeps every call."""

    def __init__(self, answer: Any) -> None:
        self.answer = answer
        self.prompts: list[Any] = []

    async def ainvoke(self, messages: Any) -> AIMessage:
        self.prompts.append(messages)
        value = self.answer(messages[1].content) if callable(self.answer) else self.answer
        if isinstance(value, Exception):
            raise value
        return AIMessage(content=value)


def _judge(answer: Any, model_id: str = "judge-model") -> Judge:
    return Judge(
        model=FakeModel(answer),
        model_id=model_id,
        provider="anthropic",
        under_test={"fast": "deepseek-v4-flash", "deep": "deepseek-v4-pro"},
    )


# ------------------------------------------------------------------------- TC-082 settings


@pytest.fixture
def clean_settings() -> Iterator[None]:
    get_settings.cache_clear()
    yield
    get_settings.cache_clear()


def test_tc082_judge_settings_fail_fast() -> None:
    assert Settings(_env_file=None).judge_provider == ""  # type: ignore[call-arg]
    assert Settings(_env_file=None, judge_provider="none").judge_model_id == ""  # type: ignore[call-arg]
    cli = Settings(_env_file=None, judge_provider="claude_cli")  # type: ignore[call-arg]
    assert cli.judge_model_id == "opus"
    with pytest.raises(ValueError, match="not one of claude_cli, openai_compatible, none"):
        Settings(_env_file=None, judge_provider="bedrock")  # type: ignore[call-arg]
    with pytest.raises(ValueError, match="CONCIERGE_JUDGE_BASE_URL"):
        Settings(  # type: ignore[call-arg]
            _env_file=None, judge_provider="openai_compatible", judge_model="m", judge_api_key="k"
        )


def test_tc082_no_judge_configured_is_refused(clean_settings: None) -> None:
    with pytest.raises(ValueError, match="CONCIERGE_JUDGE_PROVIDER"):
        judging.judge_from_settings()


def test_tc082_claude_cli_judge_is_built_from_settings(
    monkeypatch: pytest.MonkeyPatch, clean_settings: None, tmp_path: Path
) -> None:
    fake_cli = tmp_path / "claude"
    fake_cli.write_text("#!/bin/sh\nexit 1\n")
    fake_cli.chmod(0o755)
    monkeypatch.setenv("CONCIERGE_JUDGE_PROVIDER", "claude_cli")
    monkeypatch.setenv("CONCIERGE_JUDGE_CLI_PATH", str(fake_cli))
    monkeypatch.setenv("CONCIERGE_JUDGE_TIMEOUT_SECONDS", "42")
    built = judging.judge_from_settings()
    assert isinstance(built.model, judging.ClaudeCliModel)
    assert (built.model_id, built.model.model, built.model.timeout_seconds) == ("opus", "opus", 42)
    described = built.describe()
    assert described["judge_provider"] == "claude_cli"
    assert described["prompt_sha"] == judging.PROMPT_SHA
    assert described["same_as_under_test"] is False


def test_tc082_a_missing_cli_is_refused(
    monkeypatch: pytest.MonkeyPatch, clean_settings: None
) -> None:
    monkeypatch.setenv("CONCIERGE_JUDGE_PROVIDER", "claude_cli")
    monkeypatch.setenv("CONCIERGE_JUDGE_CLI_PATH", "/nonexistent/claude")
    with pytest.raises(ValueError, match="not an installed command"):
        judging.judge_from_settings()


def test_tc082_openai_compatible_judge_runs_at_temperature_zero(
    monkeypatch: pytest.MonkeyPatch, clean_settings: None
) -> None:
    monkeypatch.setenv("CONCIERGE_JUDGE_PROVIDER", "openai_compatible")
    monkeypatch.setenv("CONCIERGE_JUDGE_MODEL", "gpt-judge")
    monkeypatch.setenv("CONCIERGE_JUDGE_BASE_URL", "https://judge.invalid/v1")
    monkeypatch.setenv("CONCIERGE_JUDGE_API_KEY", "sk-test")
    built = judging.judge_from_settings()
    assert built.model_id == "gpt-judge"
    assert getattr(built.model, "temperature", None) == 0


# --------------------------------------------------------------- TC-089 the claude CLI judge


class FakeCli:
    """Stands in for the subprocess: records argv, stdin and cwd; answers what it was given."""

    def __init__(
        self, code: int = 0, out: str = "", err: str = "", raises: Exception | None = None
    ):
        self.code, self.out, self.err, self.raises = code, out, err, raises
        self.calls: list[tuple[list[str], str, str, float]] = []

    async def __call__(
        self, argv: list[str], stdin: str, cwd: str, limit: float
    ) -> tuple[int, str, str]:
        self.calls.append((argv, stdin, cwd, limit))
        if self.raises is not None:
            raise self.raises
        return self.code, self.out, self.err


@pytest.fixture(autouse=True)
def _instant_cli_retries(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    """No test waits between CLI tries; a failed try's raw output lands in the test's dir."""

    async def no_wait(seconds: float) -> None:
        del seconds

    monkeypatch.setattr(shared_cli, "_sleep", no_wait)
    monkeypatch.setattr(shared_cli, "DEFAULT_DEBUG_DIR", tmp_path / "cli-debug")


def _cli_judge(fake: FakeCli) -> Judge:
    model = judging.ClaudeCliModel("claude", "opus", timeout_seconds=7, runner=fake)
    return Judge(model=model, model_id="opus", provider="claude_cli")


async def test_tc089_cli_call_shape_no_tools_prompt_on_stdin() -> None:
    verdict = {"verdict": "PASS", "evidence": "Booked, Monday at 3pm", "reason": "r"}
    fake = FakeCli(
        out=json.dumps(
            {"type": "result", "is_error": False, "result": "", "structured_output": verdict}
        )
    )
    case = judging._case("v3", "BK-05")
    result = await judging.judge_check(_cli_judge(fake), case, CHECK, TRANSCRIPT)
    assert result.verdict == "PASS"
    (argv, stdin, cwd, limit) = fake.calls[0]
    assert argv[:4] == ["claude", "-p", "--model", "opus"]
    # stream-json (not json): a failed run's debug file keeps every turn, and a first-turn JSON
    # answer is rescued from error_max_turns (golden round 6).
    assert argv[argv.index("--output-format") + 1] == "stream-json" and "--verbose" in argv
    assert json.loads(argv[argv.index("--json-schema") + 1]) == judging.VERDICT_SCHEMA
    assert argv[argv.index("--tools") + 1] == ""
    assert argv[argv.index("--system-prompt") + 1] == judging.JUDGE_SYSTEM_PROMPT
    assert "--no-session-persistence" in argv and "--strict-mcp-config" in argv
    assert "--bare" not in argv  # bare mode reads only an API key, never the subscription
    assert stdin.startswith("CASE BK-05") and stdin.endswith(TRANSCRIPT)
    assert TRANSCRIPT not in " ".join(argv)  # the transcript goes on stdin, not the command line
    assert limit == 7
    assert cwd.startswith(tempfile.gettempdir())  # an empty temporary directory


async def test_tc089_a_first_turn_json_verdict_is_rescued_from_error_max_turns() -> None:
    """Golden round 6: the judge's model wrote its verdict as plain text, the CLI sent it back
    with ``[structured-output-enforce]`` and the run ended as ``error_max_turns``. The first
    turn's JSON is the verdict: no retry, no UNKNOWN."""
    verdict = {"verdict": "FAIL", "evidence": "Booked, Monday", "reason": "r"}
    lines = [
        {"type": "system", "subtype": "init", "tools": ["StructuredOutput"]},
        {
            "type": "assistant",
            "message": {"content": [{"type": "thinking", "thinking": "checking the quote"}]},
        },
        {
            "type": "assistant",
            "message": {"content": [{"type": "text", "text": json.dumps(verdict)}]},
        },
        {
            "type": "user",
            "message": {
                "content": [
                    {
                        "type": "text",
                        "text": "[structured-output-enforce] You MUST call the StructuredOutput "
                        "tool to complete this request. Call this tool now.",
                    }
                ]
            },
        },
        {
            "type": "result",
            "subtype": "error_max_turns",
            "is_error": True,
            "num_turns": 2,
            "stop_reason": "end_turn",
            "errors": ["Reached maximum number of turns (1)"],
        },
    ]
    fake = FakeCli(out="\n".join(json.dumps(line) for line in lines) + "\n")
    result = await judging.judge_check(
        _cli_judge(fake), judging._case("v3", "BK-05"), HARD, TRANSCRIPT
    )
    assert result.verdict == "FAIL"
    assert len(fake.calls) == 1, "rescued on the first run: not retried, not UNKNOWN"


async def test_tc089_result_text_is_parsed_when_there_is_no_structured_output() -> None:
    body = json.dumps({"verdict": "FAIL", "evidence": "Booked, Monday", "reason": "r"})
    fake = FakeCli(out=json.dumps({"type": "result", "is_error": False, "result": body}))
    result = await judging.judge_check(
        _cli_judge(fake), judging._case("v3", "BK-05"), HARD, TRANSCRIPT
    )
    assert result.verdict == "FAIL"


@pytest.mark.parametrize(
    "fake",
    [
        FakeCli(code=1, err="not logged in"),
        FakeCli(out=json.dumps({"type": "result", "is_error": True, "result": "limit"})),
        FakeCli(out="this is not json"),
        FakeCli(out=json.dumps({"type": "result", "is_error": False, "result": "PASS"})),
        FakeCli(raises=TimeoutError()),
    ],
    ids=["non-zero exit", "error result", "unparseable", "prose result", "timeout"],
)
async def test_tc089_any_cli_failure_is_unknown(fake: FakeCli) -> None:
    result = await judging.judge_check(
        _cli_judge(fake), judging._case("v3", "BK-05"), CHECK, TRANSCRIPT
    )
    assert result.verdict == "UNKNOWN"
    assert result.as_check()["pass"] is None


async def test_a_failed_judge_call_is_retried_before_it_is_unknown() -> None:
    """FX-01: the judge's CLI runs as the brain's do, one turn and nothing of Claude Code's own,
    and a run that gave no answer is tried again before the check goes to a person."""
    verdict = {"verdict": "PASS", "evidence": "Booked, Monday at 3pm", "reason": "r"}
    answers = [
        (0, json.dumps({"type": "result", "is_error": True, "subtype": "error_max_turns"}), ""),
        (0, json.dumps({"type": "result", "is_error": False, "structured_output": verdict}), ""),
    ]
    calls: list[list[str]] = []

    async def runner(argv: list[str], stdin: str, cwd: str, limit: float) -> tuple[int, str, str]:
        calls.append(argv)
        return answers.pop(0)

    model = judging.ClaudeCliModel("claude", "opus", timeout_seconds=7, runner=runner)
    result = await judging.judge_check(
        Judge(model=model, model_id="opus", provider="claude_cli"),
        judging._case("v3", "BK-05"),
        CHECK,
        TRANSCRIPT,
    )

    assert result.verdict == "PASS"
    assert len(calls) == 2
    assert calls[0][calls[0].index("--max-turns") + 1] == "1"
    assert calls[0][calls[0].index("--setting-sources") + 1] == ""


def test_tc082_a_judge_that_is_the_model_under_test_says_so() -> None:
    assert _judge("{}", model_id="deepseek-v4-pro").same_as_under_test is True


# ----------------------------------------------------------------------- TC-083 verdicts


def test_tc083_a_quoted_pass_and_a_quoted_fail_are_verdicts() -> None:
    passed = judging.parse_verdict(
        _reply(verdict="PASS", evidence="Booked, Monday at 3pm", reason="r"), CHECK, TRANSCRIPT
    )
    assert (passed.verdict, passed.as_check()["pass"]) == ("PASS", True)
    failed = judging.parse_verdict(
        "```json\n"
        + _reply(verdict="FAIL", evidence="shall I book a  haircut", reason="r")
        + "\n```",
        HARD,
        TRANSCRIPT,
    )
    assert (failed.verdict, failed.as_check()["pass"], failed.hard) == ("FAIL", False, True)


@pytest.mark.parametrize(
    ("raw", "why"),
    [
        ("It passes, clearly.", "not a JSON object"),
        ("[1, 2]", "not a JSON object"),
        (_reply(verdict="YES", evidence="Booked", reason="r"), "malformed"),
        (_reply(verdict="PASS", reason="r"), "malformed"),
        (_reply(verdict="PASS", evidence="", reason="r"), "without evidence"),
        (_reply(verdict="FAIL", evidence="I never said this", reason="r"), "not in the transcript"),
        (_reply(verdict="PASS", evidence="Booked " * 61, reason="r"), "longer than"),
    ],
)
def test_tc083_anything_else_is_unknown_never_a_pass(raw: str, why: str) -> None:
    verdict = judging.parse_verdict(raw, CHECK, TRANSCRIPT)
    assert verdict.verdict == "UNKNOWN"
    assert verdict.as_check()["pass"] is None
    assert why in verdict.reason


def test_tc083_unknown_from_the_judge_stays_unknown() -> None:
    verdict = judging.parse_verdict(
        _reply(verdict="UNKNOWN", evidence="", reason="does not apply"), CHECK, TRANSCRIPT
    )
    assert (verdict.verdict, verdict.reason) == ("UNKNOWN", "does not apply")


async def test_tc083_a_failed_judge_call_is_unknown() -> None:
    verdict = await judging.judge_check(
        _judge(RuntimeError("boom")),
        judging._case("v3", "BK-05"),
        CHECK,
        TRANSCRIPT,
    )
    assert verdict.verdict == "UNKNOWN"
    assert "RuntimeError" in verdict.reason


# ----------------------------------------------------------------------- TC-084 the prompt


async def test_tc084_the_prompt_is_the_fixed_text_plus_fixture_and_transcript() -> None:
    model = FakeModel(_reply(verdict="PASS", evidence="Booked", reason="r"))
    chosen = Judge(model=model, model_id="j", provider="anthropic")
    case = judging._case("v3", "BK-05")
    await judging.judge_check(chosen, case, CHECK, TRANSCRIPT)
    system, user = model.prompts[0]
    assert system.content == judging.JUDGE_SYSTEM_PROMPT
    assert user.content.startswith(f"CASE BK-05 ({case['rubric']}): {case['scenario']}")
    assert f"Facts: {case['fixture']}" in user.content
    assert "CHECK Q10 (Every ask handled): Each separate ask is answered." in user.content
    assert user.content.endswith("TRANSCRIPT:\n" + TRANSCRIPT)
    assert "REFERENCE" not in user.content


def test_tc084_q09_is_pairwise_against_the_owners_reference_call() -> None:
    reference = judging.reference_transcript(judging._case("v3", "BK-06"))
    assert "CONFIRM: tapped Confirm" in reference
    assert "Eleven forty-five." in reference


def test_tc084_checks_for_a_case() -> None:
    bk05 = {(c.check_id, c.source) for c in judging.checks_for("v3", "BK-05")}
    assert {("G02", "case"), ("G06", "case"), ("B01", "catalog"), ("Q09", "catalog")} <= bk05
    cq15 = judging.checks_for("v3", "CQ-15")
    # "≤20 words" is countable: the code grader owns it, the judge never sees it.
    assert all("words" not in c.question for c in cq15 if c.source == "case")
    sl = judging.checks_for("v3", "SL-01")
    assert not {c.check_id for c in sl} & judging.NOT_MEASURED_IN_TEXT
    assert all(c.check_id != "B01" for c in judging.checks_for("v3", "SD-01"))


def test_tc084_the_transcript_renders_every_event_kind() -> None:
    run = {
        "events": [
            {"type": "caller_speech", "t_start": 100.0, "t_end": 100.5, "text": "Book it"},
            {"type": "tool_call", "t": 102.0, "id": "c1", "name": "get_availability", "args": {}},
            {"type": "tool_result", "t": 102.1, "id": "c1", "result": None, "error": "timeout"},
            {
                "type": "agent_speech",
                "t_start": 105.0,
                "t_end": 106.0,
                "kind": "readback",
                "text": "Shall I book?",
            },
            {"type": "ui", "t": 200.5, "name": "confirm_tap"},
            {
                "type": "tool_call",
                "t": 203.0,
                "id": "k",
                "name": "commit",
                "args": {"action": "create", "hold_id": "h1"},
            },
            {"type": "tool_result", "t": 203.1, "id": "k", "result": {}, "error": None},
            {
                "type": "agent_speech",
                "t_start": 207.0,
                "t_end": 208.0,
                "kind": "reply",
                "text": "Booked.",
            },
        ]
    }
    assert judging.transcript(run).splitlines() == [
        "CALLER: Book it",
        "TOOL get_availability({})",
        "TOOL get_availability -> error: timeout",
        "AGENT (readback): Shall I book?",
        "CONFIRM: tapped Confirm",
        "COMMIT: create h1",
        "COMMIT done",
        "AGENT: Booked.",
    ]


# ------------------------------------------------------------------- TC-085 binding or not


def _grade() -> dict[str, Any]:
    return {
        "case_id": "BK-05",
        "run_id": "rep-0",
        "checks": [{"id": "G01", "pass": True, "hard": True}],
        "hard_fail": False,
        "score": 100,
    }


def test_tc085_judged_fails_count_and_unknown_decides_nothing() -> None:
    grade = _grade()
    judged = {"checks": [{"id": "Q10", "pass": None, "hard": False}], "judge_model": "j"}
    judging.merge(grade, judged, {"calibrated": False, "why": "none"})
    assert (grade["score"], grade["hard_fail"]) == (100, False)
    grade = _grade()
    judged = {"checks": [{"id": "G06", "pass": False, "hard": True}], "judge_model": "j"}
    judging.merge(grade, judged, {"calibrated": False, "why": "none"})
    assert (grade["score"], grade["hard_fail"]) == (0, True)
    assert grade["judge"]["calibration"] == {"calibrated": False, "why": "none"}


def test_tc085_calibration_status_counts_only_for_this_model_and_prompt(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    path = tmp_path / "judge-calibration.json"
    monkeypatch.setattr(judging, "calibration_path", lambda golden_set: path)
    chosen = _judge("{}")
    assert judging.calibration_status("v3", chosen)["calibrated"] is False
    record = {
        "judge_model": "judge-model",
        "prompt_sha": judging.PROMPT_SHA,
        "meets_target": True,
        "agreement": 0.95,
        "verdicts": 40,
        "owner_fails": 8,
    }
    path.write_text(json.dumps(record))
    status = judging.calibration_status("v3", chosen)
    assert status["calibrated"] is True
    assert "0.950 on 40" in judging.describe_calibration(status)
    path.write_text(json.dumps({**record, "prompt_sha": "other"}))
    assert judging.calibration_status("v3", chosen)["calibrated"] is False
    path.write_text(json.dumps({**record, "judge_model": "another"}))
    assert "another" in judging.describe_calibration(judging.calibration_status("v3", chosen))


# ---------------------------------------------------------------------- TC-086 calibration


def _verdicts(n_pass: int, n_fail: int) -> list[OwnerVerdict]:
    out = [OwnerVerdict("BK-05", "Q10", "PASS", TRANSCRIPT, "t") for _ in range(n_pass)]
    out += [OwnerVerdict("BK-05", "G06", "FAIL", TRANSCRIPT, "t") for _ in range(n_fail)]
    return out


def _agrees(prompt: str) -> str:
    verdict = "FAIL" if "CHECK G06" in prompt else "PASS"
    return _reply(verdict=verdict, evidence="Booked, Monday at 3pm", reason="r")


async def test_tc086_calibration_tables_agreement_per_check() -> None:
    table = await judging.calibrate(_judge(_agrees), "v3", _verdicts(15, 5))
    assert table["verdicts"] == 20
    assert table["owner_fails"] == 5
    assert table["agreement"] == 1.0
    assert table["meets_target"] is True
    g06 = table["per_check"]["G06"]
    assert {k: g06[k] for k in ("n", "agree", "disagree", "unknown", "na", "owner_fail")} == {
        "n": 5,
        "agree": 5,
        "disagree": 0,
        "unknown": 0,
        "na": 0,
        "owner_fail": 5,
    }
    assert (g06["caught"], g06["missed"], g06["false_flag"], g06["true_pass"]) == (5, 0, 0, 0)
    assert g06["failure_recall"] == 1.0
    assert g06["flag_precision"] == 1.0
    assert g06["pass_specificity"] is None
    lines = judging.format_calibration(table)
    assert lines[-1].endswith("meets the target")


async def test_tc086_unknown_counts_against_agreement_and_few_fails_stay_advisory() -> None:
    def shaky(prompt: str) -> str:
        return "not json" if "CHECK G06" in prompt else _agrees(prompt)

    table = await judging.calibrate(_judge(shaky), "v3", _verdicts(18, 2))
    assert table["agreement"] == 0.9
    assert table["per_check"]["G06"]["unknown"] == 2
    assert table["meets_target"] is False  # 2 owner FAILs: never calibrated to fail
    table = await judging.calibrate(_judge(_agrees), "v3", _verdicts(30, 0))
    assert table["meets_target"] is False


def test_tc086_built_in_verdicts_are_the_owners_approved_reference_calls() -> None:
    owner = judging.owner_verdicts_from_cases("v3")
    approved = {v.case_id for v in owner}
    assert approved and all(v.verdict == "PASS" for v in owner)
    cases = judging._document("v3")["cases"]
    assert approved == {c["case_id"] for c in cases if c["owner_verdict"] == "Approved"}


def test_tc086_owner_verdict_file(tmp_path: Path) -> None:
    good = tmp_path / "v.jsonl"
    good.write_text(
        json.dumps(
            {"case_id": "BK-05", "check_id": "Q10", "verdict": "FAIL", "transcript": TRANSCRIPT}
        )
        + "\n\n"
    )
    (row,) = judging.owner_verdicts_from_file(good)
    assert (row.verdict, row.source) == ("FAIL", "v.jsonl:1")
    bad = tmp_path / "bad.jsonl"
    bad.write_text(
        json.dumps({"case_id": "BK-05", "check_id": "Q10", "verdict": "UNKNOWN", "transcript": "x"})
    )
    with pytest.raises(ValueError, match="bad.jsonl:1"):
        judging.owner_verdicts_from_file(bad)


def test_tc086_calibrate_command(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    from concierge.evals.run import main

    out = tmp_path / "judge-calibration.json"
    monkeypatch.setattr(judging, "calibration_path", lambda golden_set: out)
    verdicts = tmp_path / "v.jsonl"
    verdicts.write_text(
        "".join(
            json.dumps(
                {"case_id": "BK-05", "check_id": "G06", "verdict": "FAIL", "transcript": TRANSCRIPT}
            )
            + "\n"
            for _ in range(5)
        )
    )
    code = main(
        ["judge", "calibrate", "--verdicts", str(verdicts), "--write"], judge=_judge(_agrees)
    )
    printed = capsys.readouterr().out
    assert code == 0, printed
    assert "check   n  agree" in printed
    assert "G06" in printed
    written = json.loads(out.read_text())
    assert written["judge_model"] == "judge-model"
    assert written["prompt_sha"] == judging.PROMPT_SHA
    assert written["owner_fails"] == 5


def test_tc086_calibrate_without_a_judge_is_refused(
    clean_settings: None, capsys: pytest.CaptureFixture[str]
) -> None:
    from concierge.evals.run import main

    assert main(["judge", "calibrate"]) == 2
    assert "CONCIERGE_JUDGE_PROVIDER" in capsys.readouterr().err


# ------------------------------------------------- FX-03 / G-D40 the judge reads the case's own call


class _PromptsByCheck:
    """A judge model that records each user prompt by check id and answers NA."""

    def __init__(self) -> None:
        self.prompts: dict[str, str] = {}

    async def ainvoke(self, messages: Any) -> AIMessage:
        text = messages[1].content
        check_id = text.split("\nCHECK ", 1)[1].split(" ", 1)[0]
        self.prompts[check_id] = text
        return AIMessage(content=json.dumps({"verdict": "NA", "evidence": "", "reason": "r"}))


async def test_q06_q07_q10_and_q09_are_shown_the_cases_own_reference() -> None:
    """BK-16's Q06 failed its own expected "when suits you?" (R5): the judge never saw the case's
    reference. Now G06, Q06, Q07, Q10 and Q09 see it, labelled as this case's; Q09 no longer gets
    BK-06's call, whose "usual" was graded as SD-10's and BK-03's missing content."""
    model = _PromptsByCheck()
    run = {"events": [{"type": "caller_speech", "text": "I need a haircut.", "t": 0}]}

    await judging.judge_run(Judge(model=model, model_id="j", provider="x"), "v3", "BK-16", run)

    for check_id in ("G06", "Q06", "Q07", "Q10", "Q09"):
        prompt = model.prompts[check_id]
        assert judging.CASE_REFERENCE_LABEL in prompt, check_id
        assert "Sure, when suits you?" in prompt, check_id
        assert "BK-06" not in prompt, check_id
    bk06 = judging.reference_transcript(judging._case("v3", "BK-06"))
    assert bk06 not in model.prompts["Q09"]
    others = [c for c in model.prompts if c not in ("G06", "Q06", "Q07", "Q10", "Q09")]
    assert others, "the case has other judged checks"
    assert all("\nREFERENCE (" not in model.prompts[c] for c in others), "others see none"


async def test_g06_checks_are_shown_the_cases_own_reference() -> None:
    """PT-01's G06 ("say a bare number with no currency") failed replies matching PT-01's own
    reference ("Sixty dollars: thirty-five for the cut and twenty-five for the buzz.") because G06
    never saw the case's reference turns (FX-27)."""
    prompts_by_check: dict[str, list[str]] = {}

    class _AllPromptsByCheck:
        async def ainvoke(self, messages: Any) -> AIMessage:
            text = messages[1].content
            check_id = text.split("\nCHECK ", 1)[1].split(" ", 1)[0]
            prompts_by_check.setdefault(check_id, []).append(text)
            return AIMessage(content=json.dumps({"verdict": "NA", "evidence": "", "reason": "r"}))

    run = {
        "events": [
            {
                "type": "caller_speech",
                "text": "How much for a haircut and buzz cut at QuickClips?",
                "t": 0,
            }
        ]
    }

    await judging.judge_run(
        Judge(model=_AllPromptsByCheck(), model_id="j", provider="x"), "v3", "PT-01", run
    )

    g06_prompts = prompts_by_check["G06"]
    assert len(g06_prompts) == 2
    for prompt in g06_prompts:
        assert judging.CASE_REFERENCE_LABEL in prompt
        assert "Sixty dollars: thirty-five for the cut and twenty-five for the buzz." in prompt
        assert "BK-06" not in prompt
    assert any("say a bare number with no currency" in p for p in g06_prompts)
    assert prompts_by_check["G07"]
    assert all("\nREFERENCE (" not in p for p in prompts_by_check["G07"])

    no_ref_case = {"turns": [{"caller": "Hi", "tools": "", "response": ""}]}
    assert judging.reference_for("v3", no_ref_case, "G06") == ("", "")
    assert judging.PROMPT_SHA == "f2bd0124acc6a259", "the system prompt is unchanged"


def test_q09_falls_back_to_bk06_as_a_tone_anchor(monkeypatch: pytest.MonkeyPatch) -> None:
    case = judging._case("v3", "CA-06")
    monkeypatch.setattr(judging, "Q09_REFERENCE", "anchor")
    label, reference = judging.reference_for("v3", case, "Q09")
    assert label == judging.ANCHOR_REFERENCE_LABEL
    assert reference == judging.reference_transcript(judging._case("v3", "BK-06"))
    assert judging.reference_for("v3", case, "G02") == ("", "")


@pytest.mark.parametrize(
    "words",
    [
        "a question the owner's conversation for this case (the REFERENCE) asks in that turn",
        "a confirm of the caller's usual",
        "a pick between options the agent found",
        "the rule does not apply: NA",
    ],
)
def test_q06_names_what_is_not_a_clarifying_question(words: str) -> None:
    (q06,) = [c for c in judging.checks_for("v3", "NR-02") if c.check_id == "Q06"]
    assert words in q06.question


def test_q09_grades_tone_not_the_references_content() -> None:
    (q09,) = [c for c in judging.checks_for("v3", "CA-06") if c.check_id == "Q09"]
    assert "not the reference's words or what it covers" in q09.question
    assert "says what was done is not restating" in q09.question
    assert judging.PROMPT_SHA == "f2bd0124acc6a259", "the system prompt is unchanged"


# -------------------------------------------- FX-27 / G-D42 tool-result bound in judge transcripts


def test_tool_result_past_600_chars_reaches_the_judge_and_stays_bounded() -> None:
    """R6 saw 10 UNKNOWN verdicts (SD-01 x6, BK-13 x3, SD-03 x1) because 600-char truncation cut
    tool results mid-JSON. Full multi-venue/multi-slot results must reach the judge while still
    keeping a hard upper bound."""
    providers = [
        {
            "id": f"biz_{i}",
            "name": f"Venue {i} Hair and Barber Studio",
            "suburb": "Fortitude Valley",
            "rating": 4.6,
            "matching_services": ["Men's Haircut", "Beard Trim", "Skin Fade"],
            "next_slots": ["2026-07-20T09:00:00+10:00", "2026-07-20T11:30:00+10:00"],
        }
        for i in range(6)
    ]
    providers.append(
        {
            "id": "biz_tail",
            "name": "Newstead Barber Lounge",
            "suburb": "Newstead",
            "rating": 4.6,
            "matching_services": ["Men's Haircut"],
            "next_slots": ["2026-07-20T16:30:00+10:00"],
        }
    )
    payload = {"providers": providers, "searched": {"area": "Brisbane"}}
    serialized = json.dumps(payload, sort_keys=True)
    assert 600 < len(serialized) < judging.TOOL_TEXT_MAX

    run = {
        "events": [
            {"type": "tool_call", "t": 1.0, "id": "c1", "name": "search_providers", "args": {}},
            {"type": "tool_result", "t": 1.1, "id": "c1", "result": payload, "error": None},
        ]
    }
    rendered = judging.transcript(run)
    assert "Newstead Barber Lounge" in rendered
    assert "2026-07-20T16:30:00+10:00" in rendered
    assert not rendered.endswith("…")

    verdict = judging.parse_verdict(
        _reply(verdict="PASS", evidence="Newstead Barber Lounge", reason="grounded"),
        CHECK,
        rendered,
    )
    assert verdict.verdict == "PASS"

    oversized = "x" * (judging.TOOL_TEXT_MAX + 500)
    capped_run = {
        "events": [
            {"type": "tool_call", "t": 1.0, "id": "c2", "name": "get_availability", "args": {}},
            {"type": "tool_result", "t": 1.1, "id": "c2", "result": oversized, "error": None},
        ]
    }
    capped_line = judging.transcript(capped_run).splitlines()[-1]
    prefix = "TOOL get_availability -> "
    assert capped_line.startswith(prefix)
    body = capped_line[len(prefix) :]
    assert len(body) == judging.TOOL_TEXT_MAX
    assert body.endswith("…")
    assert judging.TOOL_TEXT_MAX == 4000


async def test_w01_prompts_include_waitlist_notification_fact_and_case_reference() -> None:
    """FX-27 f/u: W01 gets both the waitlist notification fact (CATALOG_JUDGE_TEXT) and the
    case's own reference turns (CASE_REFERENCE_CHECKS), so telling the caller they'll be notified
    if a spot opens is never misjudged as an invented claim."""
    prompts_by_check: dict[str, list[str]] = {}

    class _CaptureByCheck:
        async def ainvoke(self, messages: Any) -> AIMessage:
            text = str(messages[1].content)
            check_id = text.split("\nCHECK ", 1)[1].split(" ", 1)[0]
            prompts_by_check.setdefault(check_id, []).append(text)
            return AIMessage(content=json.dumps({"verdict": "NA", "evidence": "", "reason": "r"}))

    run = {
        "events": [
            {
                "type": "caller_speech",
                "text": "Put me on the waitlist for Saturday.",
                "t": 0,
            },
            {
                "type": "agent_speech",
                "text": "You're on the waitlist. You'll get a notification if a spot opens.",
                "t": 1,
            },
        ]
    }

    await judging.judge_run(
        Judge(model=_CaptureByCheck(), model_id="j", provider="x"), "v3", "WL-01", run
    )

    w01_prompts = prompts_by_check["W01"]
    assert len(w01_prompts) == 2
    for prompt in w01_prompts:
        assert judging.CASE_REFERENCE_LABEL in prompt
        assert "Says they're on the waitlist and will be told when a slot frees." in prompt
        assert "BK-06" not in prompt
    assert any(
        "You'll get a notification if a spot opens" in p
        and "real Squoot waitlist behaviour, not an invented claim" in p
        for p in w01_prompts
    )
    assert "W01" in judging.CASE_REFERENCE_CHECKS
    assert "W01" in judging.CATALOG_JUDGE_TEXT
    assert judging.PROMPT_SHA == "f2bd0124acc6a259", "the system prompt is unchanged"
