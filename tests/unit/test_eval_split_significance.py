"""The committed case split and the noise-aware run comparison (``splits.py``,
``significance.py``, ``diff``/``report``/run ``--split``). Synthetic records only."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest
from langchain_core.messages import AIMessage

from concierge.evals.grading.golden import golden_dir
from concierge.evals.run import main
from concierge.evals.significance import CasePair, bootstrap_cis, compare_pairs, mcnemar_exact
from concierge.evals.splits import SPLITS, load_splits, make_split

# ----------------------------------------------------------------------------- McNemar


@pytest.mark.parametrize(
    ("b", "c", "expected"),
    [
        (0, 0, 1.0),
        (1, 1, 1.0),  # 2 * (1 + 2) / 4 = 1.5, capped
        (5, 0, 2 / 32),  # 2 * C(5,0) / 2^5
        (0, 6, 2 / 64),
        (6, 1, 2 * (1 + 7) / 128),
        # 2 * sum_{i<=7} C(17, i) / 2^17 = 2 * 41226 / 131072
        (10, 7, 2 * 41226 / 131072),
    ],
)
def test_exact_mcnemar_matches_hand_computed_values(b: int, c: int, expected: float) -> None:
    assert mcnemar_exact(b, c) == pytest.approx(expected, abs=1e-12)
    assert mcnemar_exact(c, b) == pytest.approx(expected, abs=1e-12)


def test_mcnemar_refuses_negative_counts() -> None:
    with pytest.raises(ValueError):
        mcnemar_exact(-1, 2)


# ----------------------------------------------------------------------------- bootstrap


def _pairs(spec: list[tuple[int, int]], k: int = 3) -> list[CasePair]:
    return [
        CasePair(case_id=f"XX-{i:02d}", repetitions=k, passing_before=b, passing_after=a)
        for i, (b, a) in enumerate(spec)
    ]


def test_bootstrap_is_deterministic_for_a_seed() -> None:
    pairs = _pairs([(3, 3), (0, 3), (2, 1), (3, 0), (1, 3), (3, 3), (0, 0), (2, 3)])
    first = bootstrap_cis(pairs, resamples=2000, seed=7)
    assert bootstrap_cis(pairs, resamples=2000, seed=7) == first
    assert bootstrap_cis(pairs, resamples=2000, seed=8) != first
    low, high = first["attempt_rate"]
    assert low <= high


def test_identical_sides_give_a_zero_interval_and_no_difference() -> None:
    pairs = _pairs([(3, 3), (1, 1), (0, 0), (2, 2)])
    block = compare_pairs(pairs, resamples=500)
    assert block["pass_k"]["p_value"] == 1.0
    assert block["attempts"]["ci"] == [0.0, 0.0]
    assert block["verdict"] == "no detectable difference"
    assert block["verdict_line"].startswith("no detectable difference at alpha=0.05")


def test_a_large_paired_gain_is_improved_and_its_mirror_regressed() -> None:
    gain = [(0, 3)] * 12 + [(3, 3)] * 8
    improved = compare_pairs(_pairs(gain), resamples=1000)
    assert improved["pass_k"]["fixed"] == 12 and improved["pass_k"]["regressed"] == 0
    assert improved["pass_k"]["p_value"] == pytest.approx(2 / 2**12)
    assert improved["verdict"] == "improved"
    assert "fixed 12, regressed 0" in improved["verdict_line"]
    regressed = compare_pairs(_pairs([(a, b) for b, a in gain]), resamples=1000)
    assert regressed["verdict"] == "regressed"


def test_a_small_difference_is_not_called() -> None:
    block = compare_pairs(_pairs([(0, 3), (0, 3), (3, 0)] + [(3, 3)] * 10), resamples=1000)
    assert block["pass_k"]["fixed"] == 2 and block["pass_k"]["regressed"] == 1
    assert block["verdict"] == "no detectable difference"


def test_per_attempt_mcnemar_pairs_attempts_by_index() -> None:
    pair = CasePair(
        "XX-01",
        3,
        passing_before=1,
        passing_after=2,
        attempts=((True, True), (False, True), (False, False)),
    )
    block = compare_pairs([pair], resamples=50)
    assert block["attempts"]["fixed"] == 1 and block["attempts"]["regressed"] == 0
    assert block["attempts"]["p_value"] == 1.0


# ----------------------------------------------------------------------------- split


def _cases(groups: dict[str, int], blocked: int = 2) -> list[dict[str, Any]]:
    cases = [
        {"case_id": f"{g}-{i:02d}", "runnability": {"status": "stub_now"}}
        for g, n in groups.items()
        for i in range(1, n + 1)
    ]
    cases += [
        {"case_id": f"ZZ-{i:02d}", "runnability": {"status": "capability"}}
        for i in range(1, blocked + 1)
    ]
    return cases


def test_split_is_deterministic_stratified_disjoint_and_complete() -> None:
    cases = _cases({"AA": 10, "BB": 7, "CC": 3, "DD": 1, "EE": 16})
    document = make_split(cases, golden_set="v9", seed=11)
    assert make_split(list(reversed(cases)), golden_set="v9", seed=11) == document
    splits = document["splits"]
    every = [c for s in SPLITS for c in splits[s]]
    runnable = sorted(c["case_id"] for c in cases if c["runnability"]["status"] == "stub_now")
    assert sorted(every) == runnable and len(every) == len(set(every))
    assert document["not_runnable"] == {"ZZ-01": "capability", "ZZ-02": "capability"}
    assert document["sizes"] == {"tune": 15, "select": 11, "test": 11}  # 37 x 40/30/30
    for group in ("AA", "BB", "CC", "EE"):
        assert all(document["groups"][group][s] >= 1 for s in SPLITS), group
    assert sum(document["groups"]["DD"].values()) == 1
    assert document["notes"] == ["group DD has 1 runnable case(s): it cannot be in every split"]
    assert make_split(cases, golden_set="v9", seed=12)["splits"] != splits


def test_split_keeps_committed_assignments_when_cases_are_added() -> None:
    before = make_split(_cases({"AA": 10, "BB": 7}), golden_set="v9", seed=11)
    after = make_split(_cases({"AA": 12, "BB": 7}), golden_set="v9", seed=11, previous=before)
    old = {c: s for s, ids in before["splits"].items() for c in ids}
    new = {c: s for s, ids in after["splits"].items() for c in ids}
    assert all(new[c] == s for c, s in old.items())
    assert {"AA-11", "AA-12"} <= new.keys()


def test_committed_v3_split_is_current_and_covers_every_runnable_case() -> None:
    directory = golden_dir("v3")
    cases = json.loads((directory / "cases.json").read_text(encoding="utf-8"))["cases"]
    committed = load_splits("v3")
    assert make_split(cases, golden_set="v3", seed=committed["seed"], previous=committed) == (
        committed
    )
    split_ids = sorted(c for ids in committed["splits"].values() for c in ids)
    assert split_ids == sorted(
        c["case_id"] for c in cases if c["runnability"]["status"] == "stub_now"
    )
    assert sorted(p.stem for p in (directory / "scenarios").glob("*.json")) == split_ids
    assert len(committed["not_runnable"]) + len(split_ids) == len(cases)


def test_split_command_reports_current(capsys: pytest.CaptureFixture[str]) -> None:
    assert main(["split", "--golden", "v3"]) == 0
    assert "is current" in capsys.readouterr().out


# ----------------------------------------------------------------------------- --split


def _outcome(case_id: str, verdicts: list[bool]) -> dict[str, Any]:
    return {
        "scenario_name": case_id,
        "passing_count": sum(verdicts),
        "passed": all(verdicts),
        "repetitions": len(verdicts),
        "traces": {"repetitions": [{"repetition": i, "passed": v} for i, v in enumerate(verdicts)]},
    }


def _record(path: Path, outcomes: list[dict[str, Any]]) -> Path:
    path.write_text(
        json.dumps(
            {
                "run_id": path.stem,
                "started_at": "2026-12-15T00:00:00+00:00",
                "repetitions": outcomes[0]["repetitions"],
                "scenario_names": [o["scenario_name"] for o in outcomes],
                "scenario_outcomes": outcomes,
                "passed": all(o["passed"] for o in outcomes),
                "tags": ["eval-harness", "golden_v3"],
            }
        ),
        encoding="utf-8",
    )
    return path


def _two_records(tmp_path: Path) -> tuple[Path, Path, str, str]:
    splits = load_splits("v3")["splits"]
    chosen, other = splits["select"][0], splits["test"][0]
    baseline = _record(
        tmp_path / "baseline.json",
        [_outcome(chosen, [True, False]), _outcome(other, [True, True])],
    )
    candidate = _record(
        tmp_path / "candidate.json",
        [_outcome(chosen, [True, True]), _outcome(other, [False, True])],
    )
    return baseline, candidate, chosen, other


def test_diff_tests_overall_and_per_split(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    baseline, candidate, _, _ = _two_records(tmp_path)
    export = tmp_path / "diff.json"
    assert main(["diff", str(baseline), str(candidate), "--json", str(export)]) == 0
    out = capsys.readouterr().out
    assert "## Is the difference real?" in out
    assert "**Overall:** no detectable difference at alpha=0.05" in out
    assert "**Split select:**" in out and "**Split test:**" in out
    significance = json.loads(export.read_text(encoding="utf-8"))["significance"]
    assert significance["overall"]["pass_k"]["fixed"] == 1
    assert significance["overall"]["pass_k"]["regressed"] == 1
    assert set(significance["by_split"]) == {"select", "test"}


def test_diff_split_restricts_the_comparison(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    baseline, candidate, chosen, other = _two_records(tmp_path)
    export = tmp_path / "diff.json"
    assert (
        main(["diff", str(baseline), str(candidate), "--split", "select", "--json", str(export)])
        == 0
    )
    out = capsys.readouterr().out
    assert f"| {chosen} | fixed |" in out and other not in out
    assert "**Split select:**" in out and "**Overall:**" not in out
    diff = json.loads(export.read_text(encoding="utf-8"))
    assert diff["scope"]["split"] == "select" and diff["scope"]["cases"] == 1
    assert diff["significance"]["by_split"] == {}


def test_diff_split_refuses_an_unknown_split_or_untagged_records(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    baseline, candidate, _, _ = _two_records(tmp_path)
    assert main(["diff", str(baseline), str(candidate), "--split", "train"]) == 2
    assert "unknown split" in capsys.readouterr().err
    data = json.loads(baseline.read_text(encoding="utf-8"))
    data["tags"] = []
    baseline.write_text(json.dumps(data), encoding="utf-8")
    assert main(["diff", str(baseline), str(candidate), "--split", "test"]) == 2
    assert "--split needs --golden" in capsys.readouterr().err


def test_diff_aa_compares_a_record_with_itself(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    baseline, _, _, _ = _two_records(tmp_path)
    assert main(["diff", str(baseline), "--aa"]) == 0
    out = capsys.readouterr().out
    assert "**Overall:** no detectable difference at alpha=0.05" in out
    assert "McNemar p=1" in out and "CI +0.0 to +0.0" in out


def test_report_split_shows_only_that_splits_cases(tmp_path: Path) -> None:
    baseline, _, chosen, other = _two_records(tmp_path)
    out = tmp_path / "report.html"
    assert main(["report", str(baseline), "--split", "select", "--out", str(out)]) == 0
    html = out.read_text(encoding="utf-8")
    assert chosen in html and other not in html


def _factory() -> Any:
    class Quiet:
        async def ainvoke(self, messages: Any, config: Any = None, **kwargs: Any) -> AIMessage:
            return AIMessage(content="Anything else?")

    return lambda tier, tools: Quiet()


def test_run_split_selects_only_that_splits_cases(tmp_path: Path) -> None:
    splits = load_splits("v3")["splits"]
    (expected,) = [c for c in splits["test"] if c.startswith("NR-")]
    code = main(
        ["-k", "1", "--golden", "v3", "--rubric", "New places & ratings", "--split", "test"],
        model_factory=_factory(),
        record_dir=tmp_path,
    )
    assert code in (0, 1)
    (path,) = tmp_path.glob("*.json")
    record = json.loads(path.read_text(encoding="utf-8"))
    assert [o["scenario_name"] for o in record["scenario_outcomes"]] == [expected]
    assert "split_test" in record["tags"]


def test_run_split_is_refused_without_golden_or_outside_the_split(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    assert main(["-k", "1", "--split", "test"]) == 2
    assert "--split needs --golden" in capsys.readouterr().err
    assert main(["-k", "1", "--golden", "v3", "--split", "nope"]) == 2
    assert "unknown split" in capsys.readouterr().err
    outside = load_splits("v3")["splits"]["tune"][0]
    code = main(
        ["-k", "1", "--golden", "v3", "--scenario", outside, "--split", "test"],
        model_factory=_factory(),
        record_dir=tmp_path,
    )
    assert code == 2
    assert "is in the requested split" in capsys.readouterr().err
