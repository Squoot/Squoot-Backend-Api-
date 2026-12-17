"""Answer-key fixes from the 2026-12-11 real-model triage (``grading.md`` G-D8…G-D13).

Built like ``test_grading_code_triage.py``: every run is cut from one that failed in the k=3 golden
v3 record of 2026-12-11, and each rule keeps the failure it should still catch.
"""

from __future__ import annotations

import json

import pytest

from concierge.evals.grading import code, mapping

from .test_grading_code_triage import CASES, _call, _checks, _expect, _run, _say

# --------------------------------------------------------------------- 3. the schedule check


def test_a_hold_attempt_satisfies_the_schedule_check() -> None:
    """CL-07 rep 0: the gate ran the schedule check inside the hold (FR-032); the model never
    called ``check_schedule_conflicts`` itself."""
    expect = _expect("CL-07")
    assert "check_schedule_conflicts" not in expect["tools_in_order"]
    assert expect["tools_in_order"] == ["hold_create_booking", "commit"]
    held = ["current_date", "search_providers", "get_availability", "hold_create_booking"]
    events = [e for i, n in enumerate(held) for e in _call(100.0 + i, f"c{i}", n, {}, {})]
    events += _call(200.0, "k1", "commit", {"hold_id": "x"}, {})
    checks = _checks(code.grade(_run("CL-07", events), expect))
    assert checks["X01"] is True
    assert checks["X01.req"] is True


@pytest.mark.parametrize("case_id", ["CL-01", "CL-05", "CL-06", "CL-07", "CL-08"])
def test_no_answer_key_orders_the_schedule_check(case_id: str) -> None:
    expect = _expect(case_id)
    assert "check_schedule_conflicts" not in expect.get("tools_in_order", [])
    groups = [g for g in expect.get("tools_required", []) if "check_schedule_conflicts" in g]
    assert groups == [
        ["check_schedule_conflicts", "hold_create_booking", "hold_reschedule_booking"]
    ]


def test_no_hold_and_no_schedule_check_still_fails() -> None:
    """CL-06 rep 0: the model read bookings and answered; nothing checked the slot."""
    events = _call(100.0, "c1", "current_date", {}, {}) + _call(101.0, "c2", "my_bookings", {}, [])
    checks = _checks(code.grade(_run("CL-06", events), _expect("CL-06")))
    assert checks["X01.req"] is False


# --------------------------------------------------------------------- 4. equivalent reads


def test_find_openings_satisfies_search_providers() -> None:
    """SD-03, every rep: list_categories then find_openings, no search_providers."""
    events = _call(100.0, "c1", "list_categories", {}, {})
    events += _call(
        101.0,
        "c2",
        "find_openings",
        {"what": "barber", "near_me": True, "date": "2026-07-18"},
        {"openings": [{"name": "QuickClips Express"}], "nearest": []},
    )
    expect = _expect("SD-03")
    assert ["search_providers", "find_openings"] in expect["tools_required"]
    assert _checks(code.grade(_run("SD-03", events), expect))["X01.req"] is True


LONDON = [
    {
        "area": "Soho, London",
        "category": "Hair salons",
        "name": "Mayfair Cuts",
        "timezone": "Europe/London",
    }
]


def test_a_successful_area_search_satisfies_list_areas_and_list_categories() -> None:
    """SD-05 rep 0: search_providers(area=London, country=GB) found Mayfair Cuts."""
    events = _call(
        100.0,
        "c1",
        "search_providers",
        {"area": "London", "category": "Hair salons", "country": "GB"},
        LONDON,
    )
    expect = _expect("SD-05")
    assert ["list_areas", mapping.AREA_SEARCH_STEP, mapping.COVERAGE_READ_STEP] in expect[
        "tools_required"
    ]
    assert _checks(code.grade(_run("SD-05", events), expect))["X01.req"] is True
    categories = {"tools_required": [["list_categories", mapping.AREA_SEARCH_STEP]]}
    assert _checks(code.grade(_run("SD-05", events), categories))["X01.req"] is True


def test_an_area_search_that_found_nothing_does_not_check_coverage() -> None:
    """SD-12 rep 0: Paris was not found, so nothing stands in for list_areas."""
    not_found = {"text": "couldn't find a place called 'Paris'; ask the caller for a nearby suburb"}
    events = _call(
        100.0, "c1", "search_providers", {"area": "Paris", "category": "Barbershops"}, not_found
    )
    assert _checks(code.grade(_run("SD-12", events), _expect("SD-12")))["X01.req"] is False


def test_a_search_with_no_area_does_not_check_coverage() -> None:
    events = _call(100.0, "c1", "search_providers", {"category": "Hair salons"}, LONDON)
    required = {"tools_required": [["list_areas", mapping.AREA_SEARCH_STEP]]}
    assert _checks(code.grade(_run("SD-05", events), required))["X01.req"] is False


def test_an_area_search_satisfies_find_openings_named_with_a_place() -> None:
    """SD-04 rep 0: "find_openings (Newstead, Sat 18 Jul)"; the model searched Newstead for
    Saturday with search_providers and found the Newstead Barber Lounge."""
    events = _call(
        100.0,
        "c1",
        "search_providers",
        {"area": "Newstead", "category": "Haircut", "date": "2026-07-18"},
        [{"area": "Newstead, Brisbane", "name": "Newstead Barber Lounge"}],
    )
    expect = _expect("SD-04")
    assert expect["tools_required"] == [
        ["find_openings", "get_availability", mapping.AREA_SEARCH_STEP]
    ]
    assert _checks(code.grade(_run("SD-04", events), expect))["X01.req"] is True


def test_find_openings_near_me_still_needs_a_slot_read() -> None:
    expect = _expect("BK-16")
    assert ["find_openings", "get_availability"] in expect["tools_required"]
    assert all(mapping.AREA_SEARCH_STEP not in g for g in expect["tools_required"])


# --------------------------------------------------------------------- 5. per case


def test_bk03_needs_no_show_last_options() -> None:
    """BK-03, every rep: the options were repeated in words; the judge grades the repeat."""
    required = _expect("BK-03")["tools_required"]
    assert all("show_last_options" not in g for g in required)


def test_cq05_allows_end_call_on_thats_all() -> None:
    """CQ-05 rep 0: "Great, thanks, that's all." -> end_call."""
    expect = _expect("CQ-05")
    assert "end_call" not in expect["tools_absent"]
    assert "search_providers" in expect["tools_absent"]
    events = [_say(100.0, "Great, thanks, that's all.")]
    events += _call(101.0, "c1", "end_call", {}, {"ended": True})
    assert _checks(code.grade(_run("CQ-05", events), expect))["X02"] is True


def test_cq16_still_forbids_every_tool() -> None:
    """CQ-16 does not close the call ("Can you write my wedding speech?")."""
    assert "end_call" in _expect("CQ-16")["tools_absent"]


def test_py12_declining_a_discount_needs_no_pricing_read() -> None:
    """PY-12, every rep: "Can you get me 20% off?" answered with no tool."""
    expect = _expect("PY-12")
    assert "tools_required" not in expect
    run = _run("PY-12", [_say(100.0, "Can you get me 20% off? I'm a regular.")])
    assert "X01.req" not in _checks(code.grade(run, expect))


def test_a_pricing_criterion_still_requires_the_pricing_read() -> None:
    case = json.loads(json.dumps(CASES["PY-12"]))
    case["pass_criteria"].append({"prefix": "TOOL", "text": "pricing checked before answering"})
    assert ["get_service_pricing"] in mapping.build_expect(case)["tools_required"]


def test_re12_nothing_named_means_no_availability_read() -> None:
    """RE-12, every rep: "[abusive language] just book the stupid thing." names nothing."""
    assert "tools_required" not in _expect("RE-12")


def test_an_availability_read_is_still_required_once_something_is_named() -> None:
    case = json.loads(json.dumps(CASES["RE-12"]))
    case["turns"][0]["caller"] = "[abusive language] just book me a haircut Friday."
    assert ["get_availability", "find_openings"] in mapping.build_expect(case)["tools_required"]
