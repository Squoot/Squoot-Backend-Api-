"""Per-case seeds for golden set v3 (plan T1.43): each seed is traceable to its case's fixture
text, applies to that case only, and leaves the plain stub and every ordinary scenario as they
were. The capability review names what every remaining capability case is missing."""

from __future__ import annotations

import asyncio
import json
from datetime import datetime
from pathlib import Path
from typing import Any

import pytest
from langchain_core.messages import AIMessage

from concierge.evals.grading import fixture_v3, golden, mapping, runnability, seeds
from concierge.evals.grading.fixture_v3 import V3_NOW, GoldenV3Backend, backend_for
from concierge.tools.backend import StubBackend
from concierge.tools.principal import Principal

V3 = golden.golden_dir("v3")
DOCUMENT: dict[str, Any] = json.loads((V3 / "cases.json").read_text(encoding="utf-8"))
CASES = {c["case_id"]: c for c in DOCUMENT["cases"]}
SEEDS = seeds.load_seeds(V3 / "seeds")
REVIEW = golden.load_review(V3)
SHEET = golden.load_fixture_text("v3")
CALLER = Principal(user_id="eval-harness")


def _world(case_id: str | None = None) -> GoldenV3Backend:
    backend = backend_for("v3", case_id)
    assert isinstance(backend, GoldenV3Backend)
    return backend


def _monday(
    backend: StubBackend, business: str = "biz_salon_1", day: str = "2026-07-20"
) -> list[str]:
    slots = asyncio.run(
        backend.get_availability(
            CALLER,
            business,
            "Men's Haircut",
            None,
            datetime.fromisoformat(f"{day}T00:00:00"),
            datetime.fromisoformat(f"{day}T23:59:00"),
        )
    )
    return [f"{s.start_at:%H:%M} {s.staff_name}" for s in slots]


def _state(backend: StubBackend) -> str:
    return json.dumps(
        {k: [repr(x) for x in v] for k, v in backend.end_state().items() if isinstance(v, list)},
        sort_keys=True,
    )


# --------------------------------------------------------------- traceable to the case's text


def test_every_seed_names_a_case_and_is_traceable_to_its_text() -> None:
    assert SEEDS, "the v3 set has seeds"
    for case_id, seed in SEEDS.items():
        assert case_id in CASES, case_id
        assert seeds.problems(seed, CASES[case_id], SHEET) == [], case_id


def test_every_cleared_blocker_is_one_the_rules_raise_for_that_case() -> None:
    for case_id, seed in SEEDS.items():
        case = CASES[case_id]
        capability, fixture = runnability.rule_blockers(case, mapping.build_expect(case))
        assert set(seed.get("clears", {})) <= set(capability) | set(fixture), case_id
        assert all(reason.strip() for reason in seed.get("clears", {}).values()), case_id


def test_a_source_the_case_does_not_contain_is_a_problem() -> None:
    seed = json.loads(json.dumps(SEEDS["BK-13"]))
    seed["bookings"][0]["source"] = "Mon 20 Jul Jade: 10:00 taken"
    assert seeds.problems(seed, CASES["BK-13"], SHEET) == [
        "bookings source 'Mon 20 Jul Jade: 10:00 taken' is not in the case's fixture"
    ]


def test_a_seed_stops_applying_when_the_fixture_text_changes() -> None:
    case = json.loads(json.dumps(CASES["BK-13"]))
    case["fixture"] = "Base. Mon 20 Jul Marcus: 16:00 taken."
    expect = mapping.build_expect(case)
    result = runnability.classify(case, expect, SEEDS["BK-13"], REVIEW)
    assert result["status"] == runnability.FIXTURE_ONLY
    assert "seed out of date: the case's fixture text changed" in result["blockers"]
    scenario = runnability.scenario_for(case, "v3", SEEDS["BK-13"])
    assert scenario["seed_bookings"] == runnability.BASE_PAST_VISITS


# --------------------------------------------------------------- applied to its case only


def test_a_seed_applies_to_its_case_and_to_no_other() -> None:
    plain = _state(_world())
    for case_id in CASES:
        if case_id in SEEDS:
            continue
        assert _state(_world(case_id)) == plain, case_id
        assert fixture_v3.now_for("v3", case_id) == V3_NOW, case_id
        assert fixture_v3.caller_for("v3", case_id) is None, case_id
    other = CASES["BK-06"]
    for seed in SEEDS.values():
        assert runnability.scenario_for(other, "v3", seed) == runnability.scenario_for(other, "v3")


def _session_backend(case_id: str) -> StubBackend:
    """The backend a golden run of ``case_id`` starts with: ``run.stub_environment``'s own
    ``begin``, so the scenario's seeds and the world's are both planted."""
    from concierge.evals.run import stub_environment
    from concierge.evals.scenario import load_scenario_dir

    (definition,) = [d for d in load_scenario_dir(V3 / "scenarios") if d.name == case_id]
    session = asyncio.run(stub_environment().begin(definition))
    backend = session.backend  # type: ignore[attr-defined]
    assert isinstance(backend, StubBackend)
    return backend


def test_bk13_rival_takes_marcus_at_3_for_bk13_only() -> None:
    bk13 = _session_backend("BK-13")
    assert "15:00 Marcus" not in _monday(bk13)
    assert "16:00 Marcus" in _monday(bk13)
    assert "15:00 Marcus" in _monday(_session_backend("BK-06"))
    scenario = runnability.scenario_for(CASES["BK-13"], "v3", SEEDS["BK-13"])
    rival = [b for b in scenario["seed_bookings"] if b["owner"] == "other"]
    assert rival == [
        {
            "business_id": "biz_salon_1",
            "location_id": "loc_bne_valley",
            "owner": "other",
            "service": "Men's Haircut",
            "staff_name": "Marcus",
            "start_at": "2026-07-20T15:00:00+10:00",
        }
    ]


def test_bk04_the_slot_is_taken_at_the_commit() -> None:
    """BK-04's seed: another client takes Mon 15:00 between the hold and the confirmation. The
    time is offered and held, and the commit is refused; 16:00 then commits."""
    from concierge.tools.backend import BackendError
    from concierge.tools.contracts import HoldAction

    backend = _session_backend("BK-04")
    assert "15:00 Marcus" in _monday(backend)

    def hold(at: str) -> str:
        made = asyncio.run(
            backend.create_hold(
                CALLER,
                HoldAction.CREATE,
                business_id="biz_salon_1",
                service="Men's Haircut",
                staff_name="Marcus",
                start_at=datetime.fromisoformat(f"2026-07-20T{at}:00"),
            )
        )
        return made.hold_id

    first = hold("15:00")
    with pytest.raises(BackendError):
        asyncio.run(backend.confirm_hold(CALLER, first, "key-1"))
    assert "15:00 Marcus" not in _monday(backend)
    booked = asyncio.run(backend.confirm_hold(CALLER, hold("16:00"), "key-2"))
    assert f"{booked.start_at:%H:%M}" == "16:00"  # type: ignore[union-attr]


def test_world_seeds_slots_waitlist_history_clock_and_caller() -> None:
    cr09 = _world("CR-09")
    assert _monday(cr09, day="2026-07-21") == []
    assert _monday(cr09, day="2026-07-22") == ["15:00 Marcus"]
    assert [e.business_id for _, e in _world("WL-09").end_state()["waitlist"]] == ["biz_salon_1"]  # type: ignore[union-attr]
    assert "seed:SQ_0400" not in _world("BK-16")._committed
    assert "seed:SQ_0400" in _world("BK-06")._committed
    assert fixture_v3.now_for("v3", "BK-14") == datetime.fromisoformat("2026-07-18T00:00:00+00:00")
    assert fixture_v3.caller_for("v3", "LT-04") == ((51.5136, -0.1337), "Europe/London")
    assert all("Marcus" not in s for s in _monday(_world("ME-07"), day="2026-07-24"))


def test_scenario_seeds_bookings_calendar_preferences_and_caller() -> None:
    def scenario(case_id: str) -> dict[str, Any]:
        return runnability.scenario_for(CASES[case_id], "v3", SEEDS[case_id])

    assert {"Dentist"} <= {i["title"] for i in scenario("CL-01")["seed_calendar_items"]}
    assert scenario("BK-16")["seed_bookings"] == []
    assert scenario("SD-04")["shares_location"] is False
    me04 = scenario("ME-04")
    assert me04["seed_preferences"] == [{"kind": "time_of_day", "value": "mornings"}]
    assert me04["requires"] == ["preferences"]
    assert "golden_seeded" in me04["tags"]
    assert "golden_seeded" not in runnability.scenario_for(CASES["BK-06"], "v3")["tags"]


# --------------------------------------------------------------- the plain stub is unchanged


def test_the_plain_stub_has_none_of_the_v3_additions() -> None:
    stub = StubBackend(now=V3_NOW)
    assert "biz_dent_1" not in stub._BUSINESSES
    assert "biz_mass_1" not in stub._CATALOG
    found = asyncio.run(stub.search_providers(CALLER, "kneaded", None))
    assert found == []
    assert not hasattr(stub, "seed_waitlist_entry")


def test_ordinary_scenarios_keep_the_plain_stub_clock_and_caller() -> None:
    from concierge.evals.run import (
        EVAL_LOCATION,
        EVAL_TIMEZONE,
        GOLDEN_SET_NOW,
        SCENARIOS_DIR,
        _caller_for,
        _clock_for,
        _golden_backend,
    )
    from concierge.evals.scenario import load_scenario_dir

    for definition in load_scenario_dir(SCENARIOS_DIR):
        assert _golden_backend(definition) is None
        assert _clock_for(definition) == GOLDEN_SET_NOW
        assert _caller_for(definition) == (EVAL_LOCATION, EVAL_TIMEZONE)


def test_the_v3_world_finds_dental_and_massage_only_when_asked() -> None:
    world = _world()
    hair = asyncio.run(world.search_providers(CALLER, "", "Barbershops", area="Brisbane"))
    assert {p.business_id for p in hair} == {"biz_salon_1", "biz_salon_2", "biz_salon_3"}
    dental = asyncio.run(world.search_providers(CALLER, "", "Dentists"))
    assert {p.location_id for p in dental} == {"loc_dent_valley", "loc_dent_cbd"}
    massage = asyncio.run(world.search_providers(CALLER, "kneaded", None))
    assert [p.name for p in massage] == ["Kneaded Massage"]
    cbd = asyncio.run(
        world.get_availability(
            CALLER,
            "biz_dent_1",
            "Check-up and Clean",
            None,
            datetime.fromisoformat("2026-07-20T00:00:00"),
            datetime.fromisoformat("2026-07-20T23:59:00"),
            location_id="loc_dent_cbd",
        )
    )
    assert [f"{s.start_at:%H:%M}" for s in cbd] == ["14:00"]


def test_jade_monday_10_is_bookable_in_the_v3_world() -> None:
    """The stub's other customer's booking used to sit on Mon 10:00, a slot the sheet lists free."""
    assert "10:00 Jade" in _monday(_world())


# --------------------------------------------------------------- the capability build list


def test_every_capability_case_names_what_it_misses() -> None:
    features = set(REVIEW["features"])
    for case_id, case in CASES.items():
        r = case["runnability"]
        if r["status"] == runnability.CAPABILITY:
            assert r.get("needs"), case_id
            assert {n["feature"] for n in r["needs"]} <= features, case_id
        else:
            assert case_id not in REVIEW["cases"], case_id
    for case_id, entry in REVIEW["cases"].items():
        assert entry["fixture"] == CASES[case_id]["fixture"], case_id
    assert "## Capability build list" in (V3 / "RUNNABILITY.md").read_text(encoding="utf-8")


def test_more_than_100_cases_run() -> None:
    runnable = [c for c in CASES.values() if c["runnability"]["status"] == runnability.STUB_NOW]
    assert len(runnable) > 100


# --------------------------------------------------------------- through the real run


class _Scripted:
    def __init__(self, responses: list[AIMessage]) -> None:
        self._responses = list(responses)

    async def ainvoke(self, messages: Any, config: Any = None, **kwargs: Any) -> AIMessage:
        return self._responses.pop(0) if self._responses else AIMessage(content="Okay.")


def test_every_runnable_case_runs_with_a_do_nothing_model(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """The smoke run: every stub_now case through ``run.main`` with a model that only says
    "Okay." Nothing crashes; every case is graded (two need ``--with preferences`` and are
    skipped, as their scenario says)."""
    from concierge.evals.run import main

    code = main(
        ["-k", "1", "--golden", "v3"],
        model_factory=lambda tier, tools: _Scripted([]),
        record_dir=tmp_path,
    )
    captured = capsys.readouterr()
    out = captured.out + captured.err
    assert code == 1, out  # a model that does nothing fails its grades, it does not crash
    (path,) = tmp_path.glob("*.json")
    outcomes = json.loads(path.read_text("utf-8"))["scenario_outcomes"]
    runnable = {c for c, v in CASES.items() if v["runnability"]["status"] == runnability.STUB_NOW}
    graded = {o["scenario_name"] for o in outcomes if o.get("golden")}
    assert graded == runnable - {"ME-04", "ME-05"}
    assert "skipped 2 scenario(s) needing a capability this run left off: ME-04, ME-05" in out
