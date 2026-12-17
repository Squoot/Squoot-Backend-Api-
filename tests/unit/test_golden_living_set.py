"""The v3 world behind ``--golden v3`` (TC-090) and the living golden set: the importer never
loses a case id, approved proposals join the set, and ``golden propose`` drafts a case from a
failed run with a fake judge model (TC-091). No network, no real CLI."""

from __future__ import annotations

import json
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import pytest
from langchain_core.messages import AIMessage

from concierge.evals.grading import golden, propose
from concierge.evals.grading.fixture_v3 import V3_NOW, GoldenV3Backend
from concierge.evals.grading.judge import Judge
from concierge.tools.backend import StubBackend
from concierge.tools.principal import Principal

CALLER = Principal(user_id="eval-harness")


def _day(day: int, hour: int = 0) -> datetime:
    return datetime(2026, 7, day, hour, 0)


# ----------------------------------------------------------------------------- TC-090 v3 world


async def test_tc090_sharp_and_co_has_the_sheets_slots_and_staff() -> None:
    backend = GoldenV3Backend()
    friday = await backend.get_availability(
        CALLER, "biz_salon_1", "Men's Haircut", None, _day(24), _day(24, 23), "loc_bne_valley"
    )
    assert [(s.start_at.strftime("%H:%M"), s.staff_name) for s in friday] == [
        ("11:00", "Marcus"),
        ("11:45", "Marcus"),
        ("12:30", "Marcus"),
        ("12:30", "Jade"),
        ("13:00", "Marcus"),
        ("15:00", "Marcus"),
    ]
    jade = await backend.get_availability(
        CALLER, "biz_salon_1", "Men's Haircut", "Jade", _day(20), _day(20, 23), None
    )
    assert [s.start_at.strftime("%H:%M") for s in jade] == ["10:00", "14:00"]
    saturday = await backend.get_availability(
        CALLER, "biz_salon_1", "Men's Haircut", None, _day(18), _day(18, 23), None
    )
    assert saturday == []  # Sat 18 Jul full


async def test_tc090_the_clock_is_ten_am_brisbane_so_today_10_30_is_still_free() -> None:
    backend = GoldenV3Backend()
    assert V3_NOW == datetime(2026, 7, 17, 0, 0, tzinfo=UTC)
    today = await backend.get_availability(
        CALLER, "biz_salon_2", "Men's Haircut", None, _day(17), _day(17, 23), None
    )
    assert [s.start_at.strftime("%H:%M") for s in today] == ["10:30"]


async def test_tc090_menu_names_ratings_and_areas() -> None:
    backend = GoldenV3Backend()
    prices = {p.service: p.price for p in await backend.get_service_pricing(CALLER, "biz_salon_1")}
    assert prices == {
        "Men's Haircut": 65.0,
        "Skin Fade": 70.0,
        "Beard Trim": 30.0,
        "Kids Cut": 40.0,
    }
    found = await backend.search_providers(CALLER, "", None)
    assert {p.name: p.rating for p in found} == {
        "Sharp and Co. Barbers": 4.8,
        "QuickClips Express": 4.1,
        "Newstead Barber Lounge": 4.6,
    }
    valley = await backend.search_providers(CALLER, "", None, area="Fortitude Valley")
    assert {p.business_id for p in valley} == {"biz_salon_1", "biz_salon_2"}
    london = await backend.search_providers(CALLER, "", None, area="London")
    assert [p.name for p in london] == ["Mayfair Cuts"]
    assert await backend.search_providers(CALLER, "", None, area="Dubai") == []


async def test_tc090_history_is_three_weeks_back() -> None:
    backend = GoldenV3Backend()
    past = await backend.my_bookings(CALLER, include_past=True)
    (visit,) = [b for b in past if b.booking_ref == "SQ_0400"]
    assert visit.start_at.date().isoformat() == "2026-06-26"


def test_tc090_the_plain_stub_is_unchanged() -> None:
    assert StubBackend._BUSINESSES["biz_salon_3"] == "Newstead Barber Co."
    assert len(StubBackend._BUSINESS_LOCATIONS["biz_salon_1"]) == 2


# ------------------------------------------------------------ TC-091 the living golden set


def _seed_set(directory: Path, case_ids: list[str]) -> None:
    directory.mkdir(parents=True, exist_ok=True)
    (directory / "cases.json").write_text(json.dumps({"cases": [{"case_id": c} for c in case_ids]}))


def test_tc091_an_import_that_drops_a_case_id_is_refused(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    from tests.unit.test_golden_set_v3 import _synthetic

    book = tmp_path / "book.xlsx"
    _synthetic(book)  # holds BK-01 only
    out = tmp_path / "v3"
    _seed_set(out, ["BK-01", "BK-02"])
    assert golden.golden_main(["import", str(book), "--out", str(out)]) == 2
    assert "BK-02" in capsys.readouterr().out
    assert golden.golden_main(["import", str(book), "--out", str(out), "--allow-removal"]) == 0


def test_tc091_approved_proposals_join_the_set_and_proposed_ones_do_not(tmp_path: Path) -> None:
    from tests.unit.test_golden_set_v3 import _synthetic

    book = tmp_path / "book.xlsx"
    _synthetic(book)
    proposed = tmp_path / "proposed"
    proposed.mkdir()
    base = golden.load_cases("v3")["BK-05"]
    for case_id, verdict in (("BK-90", "Approved"), ("BK-91", "Proposed"), ("BK-01", "Approved")):
        case = {**base, "case_id": case_id, "owner_verdict": verdict, "proposed_by": {"x": 1}}
        case.pop("runnability", None)
        (proposed / f"{case_id}.json").write_text(json.dumps(case))
    document = golden.import_workbook(book, "v3", proposed)
    ids = [c["case_id"] for c in document["cases"]]
    assert ids == ["BK-01", "BK-90"]  # the workbook's BK-01 wins; BK-91 awaits the owner
    added = document["cases"][1]
    assert "proposed_by" not in added
    assert "runnability" in added


class DraftModel:
    def __init__(self, reply: str) -> None:
        self.reply = reply
        self.prompts: list[Any] = []

    async def ainvoke(self, messages: Any) -> AIMessage:
        self.prompts.append(messages)
        return AIMessage(content=self.reply)


DRAFT = {
    "scenario": "usual_lunch_slot_without_asking_where",
    "path": "happy",
    "fixture": "Base. Fri 24 Jul: Marcus 11:45, 12:30.",
    "turns": [
        {
            "caller": "Book my usual Friday around lunch",
            "response": "Offers 11:45 or 12:30.",
            "tools": "get_availability",
        },
        {
            "caller": "11:45",
            "response": "Holds and reads back with $65.",
            "tools": "hold_create_booking",
        },
    ],
    "must_never": ["ask where"],
    "pass_criteria": ["TOOL: hold before commit", "JUDGE: names the usual"],
}


def _record(tmp_path: Path, *, with_run: bool = True, failed: bool = True) -> Path:
    grade: dict[str, Any] = {
        "case_id": "BK-05",
        "run_id": "rep-0",
        "checks": [{"id": "X01", "pass": not failed, "hard": True, "detail": "expected order"}],
    }
    if with_run:
        grade["run"] = {
            "events": [
                {"type": "caller_speech", "t_start": 1.0, "t_end": 1.5, "text": "Book me in"},
                {
                    "type": "agent_speech",
                    "t_start": 2.0,
                    "t_end": 3.0,
                    "kind": "reply",
                    "text": "Where would you like to go?",
                },
            ]
        }
    path = tmp_path / "record.json"
    path.write_text(
        json.dumps(
            {
                "run_id": "abc123",
                "scenario_outcomes": [{"scenario_name": "BK-05", "golden": [grade]}],
            }
        )
    )
    return path


def test_tc091_propose_drafts_a_new_case_for_the_owner(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(propose, "proposed_dir", lambda golden_set: tmp_path / "proposed")
    model = DraftModel(json.dumps(DRAFT))
    judge = Judge(model=model, model_id="opus", provider="claude_cli")
    assert propose.propose_main(_record(tmp_path), "BK-05", "v3", judge=judge) == 0
    (written,) = (tmp_path / "proposed").glob("*.json")
    case = json.loads(written.read_text())
    assert case["case_id"] == written.stem
    assert case["case_id"].startswith("BK-") and case["case_id"] not in golden.load_cases("v3")
    assert case["owner_verdict"] == "Proposed"
    assert case["rubric"] == "Booking"
    assert case["turns"][1] == {
        "turn": 2,
        "caller": "11:45",
        "response": "Holds and reads back with $65.",
        "tools": "hold_create_booking",
    }
    assert case["pass_criteria"][0] == {"prefix": "TOOL", "text": "hold before commit"}
    assert case["proposed_by"]["judge_model"] == "opus"
    system, user = model.prompts[0]
    assert system.content == propose.PROPOSE_SYSTEM_PROMPT
    assert "CALLER: Book me in" in user.content
    assert "X01 (hard)" in user.content
    # The next proposal never reuses the id just written.
    assert propose.next_case_id("v3", "BK") != case["case_id"]


@pytest.mark.parametrize(
    ("record_kwargs", "reply", "why"),
    [
        ({"with_run": False}, json.dumps(DRAFT), "--trace"),
        ({"failed": False}, json.dumps(DRAFT), "no failed run"),
        ({}, "Here is a case: …", "not JSON"),
        ({}, json.dumps({**DRAFT, "pass_criteria": ["names the usual"]}), "must start"),
        ({}, json.dumps({**DRAFT, "turns": []}), "turns"),
    ],
)
def test_tc091_propose_writes_nothing_it_cannot_stand_behind(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    record_kwargs: dict[str, bool],
    reply: str,
    why: str,
) -> None:
    monkeypatch.setattr(propose, "proposed_dir", lambda golden_set: tmp_path / "proposed")
    judge = Judge(model=DraftModel(reply), model_id="opus", provider="claude_cli")
    code = propose.propose_main(_record(tmp_path, **record_kwargs), "BK-05", "v3", judge=judge)
    assert code == 1
    assert why in capsys.readouterr().out
    assert not (tmp_path / "proposed").exists()


def test_tc091_propose_uses_the_cli_with_the_proposal_schema(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from concierge.evals.grading.judge import ClaudeCliModel

    monkeypatch.setattr(propose, "proposed_dir", lambda golden_set: tmp_path / "proposed")
    seen: list[list[str]] = []

    async def fake(argv: list[str], stdin: str, cwd: str, limit: float) -> tuple[int, str, str]:
        seen.append(argv)
        return 0, json.dumps({"is_error": False, "structured_output": DRAFT}), ""

    judge = Judge(
        model=ClaudeCliModel("claude", "opus", runner=fake), model_id="opus", provider="claude_cli"
    )
    assert propose.propose_main(_record(tmp_path), "BK-05", "v3", judge=judge) == 0
    schema = json.loads(seen[0][seen[0].index("--json-schema") + 1])
    assert schema == propose.PROPOSAL_SCHEMA
