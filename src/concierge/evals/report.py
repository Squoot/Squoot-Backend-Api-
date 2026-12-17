"""``python -m concierge.evals report``: run records rendered as one static HTML page.

    uv run python -m concierge.evals report <record.json> [<record2.json> ...] --out report.html

One self-contained file: inline CSS, no script, no external asset. Collapsing uses ``<details>``.

- A table of the records given (run id, start, commit, k, backend, capabilities, models).
- A summary table, one row per scenario: its tags, the tool order its ``tool_sequence``
  assertions expect, and per record the pass count (m/k) and the most common actual tool order.
- Then, per scenario, every repetition turn by turn (collapsed unless it failed): the caller's
  words, each model pass's tool calls with arguments and a result gist, the confirm gate's events,
  the reply, cost and time, and the assertions that failed at that turn, highlighted.

Several records are shown side by side per scenario, the first as the baseline and the last as the
candidate. The turn-by-turn view and the tool orders need a ``--trace`` run
(``transcript.py``); a record without one still shows its pass counts.

A ``--golden`` record (the owner's golden set, ``grading/``) adds a Golden section for the
candidate record: per rubric score and pass^k, then per case the score, pass^k, hard fails, the
code checks and judged checks that failed, what needs a person, and the tracked metrics (words per
reply, agent turns against the case's expected count, turn latency p50/p90). Timing checks read
"not measured" in a text run.

Every value from a record is HTML-escaped: a reply is text, never markup.
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from collections.abc import Sequence
from html import escape
from pathlib import Path
from typing import Any

from concierge.evals.records import RunRecord, ScenarioOutcome, read_run_record

_CSS = """
:root { color-scheme: light; }
body { font: 15px/1.5 system-ui, -apple-system, "Segoe UI", sans-serif; color: #1a1a1a;
       background: #ffffff; margin: 1.5rem auto; max-width: 110rem; padding: 0 1rem; }
h1, h2, h3, h4 { line-height: 1.25; }
h3 { margin-top: 2.5rem; border-top: 2px solid #444; padding-top: 0.75rem; }
table { border-collapse: collapse; margin: 0.5rem 0 1.5rem; width: 100%; }
caption { text-align: left; font-weight: 600; padding: 0.25rem 0; }
th, td { border: 1px solid #8a8a8a; padding: 0.35rem 0.5rem; text-align: left;
         vertical-align: top; }
th { background: #ececec; }
code, .mono { font-family: ui-monospace, SFMono-Regular, Menlo, Consolas, monospace;
              font-size: 0.9em; }
.pass { color: #0b5d1e; font-weight: 600; }
.fail { color: #8b0000; font-weight: 600; }
.runs-grid { display: grid; gap: 1rem;
             grid-template-columns: repeat(var(--cols, 1), minmax(0, 1fr)); }
.column { min-width: 0; }
details { border: 1px solid #8a8a8a; border-radius: 4px; margin: 0.5rem 0; padding: 0 0.75rem; }
details[open] { padding-bottom: 0.5rem; }
details.failed { border-left: 6px solid #8b0000; background: #fff6f6; }
summary { cursor: pointer; padding: 0.4rem 0; font-weight: 600; }
.turn { border-top: 1px solid #c4c4c4; padding: 0.5rem 0; }
.turn.failed { background: #fdecea; border-left: 4px solid #8b0000; padding-left: 0.5rem; }
.turn h5 { margin: 0 0 0.25rem; font-size: 1em; }
dl { margin: 0; display: grid; grid-template-columns: 7rem minmax(0, 1fr); gap: 0.2rem 0.75rem; }
dt { font-weight: 600; color: #333; }
dd { margin: 0; overflow-wrap: anywhere; }
ol, ul { margin: 0; padding-left: 1.25rem; }
.muted { color: #555; }
.failures { margin: 0.25rem 0; }
.failures li { color: #8b0000; }
"""


def _role(index: int, count: int) -> str:
    if count == 1:
        return "record"
    if index == 0:
        return "baseline"
    if index == count - 1:
        return "candidate"
    return f"baseline {index + 1}"


def _record_label(record: RunRecord, index: int, count: int) -> str:
    return f"{_role(index, count)} · {record.run_id}"


def format_sequence(sequence: Sequence[Any]) -> str:
    """``a → {b | c} → d``: an unordered group in braces; an empty order is ``(no tool calls)``."""
    if not sequence:
        return "(no tool calls)"
    parts = [
        "{" + " | ".join(str(x) for x in step) + "}" if isinstance(step, list) else str(step)
        for step in sequence
    ]
    return " → ".join(parts)


def _expected(outcomes: Sequence[ScenarioOutcome | None]) -> str:
    for outcome in reversed(outcomes):
        if outcome is not None and outcome.traces is not None:
            sequences = outcome.traces.get("expected_tool_sequences") or []
            if not sequences:
                return "(no tool_sequence assertion)"
            return "; ".join(format_sequence(s) for s in sequences)
    return "(not traced)"


def most_common_sequence(outcome: ScenarioOutcome) -> tuple[list[str], int, int] | None:
    """The actual tool order the most repetitions took: (order, how many, out of). ``None`` when
    the outcome holds no trace."""
    if outcome.traces is None:
        return None
    reps = outcome.traces.get("repetitions") or []
    if not reps:
        return None
    counts = Counter(tuple(r.get("tool_sequence") or []) for r in reps)
    sequence, count = counts.most_common(1)[0]
    return list(sequence), count, len(reps)


def _verdict(passed: bool) -> str:
    return '<span class="pass">PASSED</span>' if passed else '<span class="fail">FAILED</span>'


def _runs_table(records: Sequence[RunRecord]) -> str:
    rows = []
    for i, record in enumerate(records):
        flags = (
            ", ".join(f"{k}={'on' if v else 'off'}" for k, v in sorted(record.flags.items()))
            if record.flags
            else "—"
        )
        models = (
            ", ".join(f"{k}: {v}" for k, v in sorted(record.model_ids.items()))
            if record.model_ids
            else "—"
        )
        passed = sum(1 for o in record.scenario_outcomes if o.passed)
        rows.append(
            "<tr>"
            f'<th scope="row">{escape(_role(i, len(records)))}</th>'
            f'<td class="mono">{escape(record.run_id)}</td>'
            f"<td>{escape(record.started_at)}</td>"
            f'<td class="mono">{escape(record.git_commit or "—")}</td>'
            f"<td>{record.repetitions}</td>"
            f"<td>{escape(record.backend)}</td>"
            f"<td>{escape(flags)}</td>"
            f"<td>{escape(models)}</td>"
            f"<td>{passed}/{len(record.scenario_outcomes)} {_verdict(record.passed)}</td>"
            "</tr>"
        )
    return (
        "<table><caption>Records</caption><thead><tr>"
        '<th scope="col">Role</th><th scope="col">Run id</th><th scope="col">Started</th>'
        '<th scope="col">Commit</th><th scope="col">k</th><th scope="col">Backend</th>'
        '<th scope="col">Capabilities</th><th scope="col">Models</th>'
        '<th scope="col">Scenarios passed</th>'
        "</tr></thead><tbody>" + "".join(rows) + "</tbody></table>"
    )


def _anchor(name: str) -> str:
    return "scenario-" + "".join(c if c.isalnum() or c in "-_" else "-" for c in name)


def _scenario_names(records: Sequence[RunRecord]) -> list[str]:
    names: list[str] = []
    for record in records:
        for outcome in record.scenario_outcomes:
            if outcome.scenario_name not in names:
                names.append(outcome.scenario_name)
    return names


def _outcomes(records: Sequence[RunRecord], name: str) -> list[ScenarioOutcome | None]:
    return [
        next((o for o in r.scenario_outcomes if o.scenario_name == name), None) for r in records
    ]


def _summary_cell(outcome: ScenarioOutcome | None) -> str:
    if outcome is None:
        return '<td class="muted">not run</td><td class="muted">—</td>'
    score = f"{outcome.passing_count}/{outcome.repetitions} {_verdict(outcome.passed)}"
    common = most_common_sequence(outcome)
    actual = (
        f'{escape(format_sequence(common[0]))} <span class="muted">({common[1]}/{common[2]})</span>'
        if common is not None
        else '<span class="muted">(not traced)</span>'
    )
    return f'<td>{score}</td><td class="mono">{actual}</td>'


def _summary_table(records: Sequence[RunRecord], names: Sequence[str]) -> str:
    head = '<th scope="col">Scenario</th><th scope="col">Tags</th>'
    head += '<th scope="col">Expected tool order</th>'
    for i, record in enumerate(records):
        label = escape(_record_label(record, i, len(records)))
        head += f'<th scope="col">Pass ({label})</th>'
        head += f'<th scope="col">Most common actual order ({label})</th>'
    rows = []
    for name in names:
        outcomes = _outcomes(records, name)
        tags = next((o.tags for o in reversed(outcomes) if o is not None), [])
        cells = "".join(_summary_cell(o) for o in outcomes)
        rows.append(
            f'<tr><th scope="row"><a href="#{_anchor(name)}">{escape(name)}</a></th>'
            f"<td>{escape(', '.join(tags)) or '—'}</td>"
            f'<td class="mono">{escape(_expected(outcomes))}</td>{cells}</tr>'
        )
    return (
        "<table><caption>Summary per scenario</caption><thead><tr>"
        + head
        + "</tr></thead><tbody>"
        + "".join(rows)
        + "</tbody></table>"
    )


def _call(call: dict[str, Any]) -> str:
    args = ", ".join(
        f"{escape(str(k))}={escape(json.dumps(v, ensure_ascii=False, default=str))}"
        for k, v in (call.get("args") or {}).items()
    )
    result = call.get("result") or ""
    line = f"<code>{escape(str(call.get('name', '')))}({args})</code>"
    if result:
        line += f" → {escape(result)}"
    return f"<li>{line}</li>"


def _passes(turn: dict[str, Any]) -> str:
    passes = turn.get("passes") or []
    if not passes:
        return '<span class="muted">none</span>'
    items = []
    for p in passes:
        calls = p.get("tool_calls") or []
        body = (
            "<ul>" + "".join(_call(c) for c in calls) + "</ul>"
            if calls
            else '<span class="muted">no tool calls (reply)</span>'
        )
        items.append(f"<li>Pass {p.get('pass')}: {body}</li>")
    return "<ol>" + "".join(items) + "</ol>"


def _gate(turn: dict[str, Any]) -> str:
    events = turn.get("gate") or []
    if not events:
        return '<span class="muted">—</span>'
    return (
        "<ul>"
        + "".join(
            f"<li><strong>{escape(str(e.get('event', '')))}</strong>"
            + (f": {escape(str(e['detail']))}" if e.get("detail") else "")
            + "</li>"
            for e in events
        )
        + "</ul>"
    )


def _cost(turn: dict[str, Any]) -> str:
    calls = turn.get("model_calls")
    tokens = turn.get("prompt_tokens")
    seconds = turn.get("seconds")
    parts = [
        f"{calls} model call(s)" if calls is not None else "model calls not measured",
        f"{tokens:,} prompt tokens" if tokens is not None else "prompt tokens not reported",
        f"{seconds:.2f} s" if isinstance(seconds, int | float) else "",
    ]
    return escape(", ".join(p for p in parts if p))


def _turn(turn: dict[str, Any]) -> str:
    failed = turn.get("failed_assertions") or []
    css = "turn failed" if failed else "turn"
    heading = f"Turn {turn.get('turn')} · {turn.get('kind')}"
    if failed:
        heading += " · FAILED"
    rows = [
        ("Caller", escape(str(turn.get("caller", "")))),
        ("Model passes", _passes(turn)),
        ("Gate", _gate(turn)),
        ("Reply", escape(str(turn.get("reply") or "")) or '<span class="muted">(no reply)</span>'),
        ("Cost", _cost(turn)),
    ]
    if failed:
        rows.append(
            (
                "Failed",
                '<ul class="failures">'
                + "".join(
                    f"<li><strong>{escape(str(f.get('assertion', '')))}</strong>: "
                    f"{escape(str(f.get('reason', '')))}</li>"
                    for f in failed
                )
                + "</ul>",
            )
        )
    body = "".join(f"<dt>{label}</dt><dd>{value}</dd>" for label, value in rows)
    return f'<div class="{css}"><h5>{escape(heading)}</h5><dl>{body}</dl></div>'


def _repetition(rep: dict[str, Any], repetitions: int) -> str:
    passed = bool(rep.get("passed"))
    index = int(rep.get("repetition", 0))
    turns = rep.get("turns") or []
    summary = (
        f"Repetition {index + 1}/{repetitions} — {_verdict(passed)} · "
        f"{escape(format_sequence(rep.get('tool_sequence') or []))}"
    )
    parts = []
    diverged = rep.get("diverged_at_turn")
    if diverged is not None:
        parts.append(f'<p class="fail">The script could not run turn {int(diverged)}.</p>')
    loose = [f for f in rep.get("failures") or [] if f.get("turn") is None]
    if loose:
        parts.append(
            '<p>Failures not tied to one turn:</p><ul class="failures">'
            + "".join(
                f"<li><strong>{escape(str(f.get('assertion', '')))}</strong>"
                + (" (advisory)" if f.get("subjective") else "")
                + f": {escape(str(f.get('reason', '')))}</li>"
                for f in loose
            )
            + "</ul>"
        )
    parts.extend(_turn(t) for t in turns)
    if not turns:
        parts.append('<p class="muted">No turn completed.</p>')
    css = "" if passed else ' class="failed"'
    opened = "" if passed else " open"
    return f"<details{css}{opened}><summary>{summary}</summary>{''.join(parts)}</details>"


def _column(record: RunRecord, outcome: ScenarioOutcome | None, label: str) -> str:
    head = f"<h4>{escape(label)}</h4>"
    if outcome is None:
        return f'<div class="column">{head}<p class="muted">Not run in this record.</p></div>'
    score = f"<p>{outcome.passing_count}/{outcome.repetitions} {_verdict(outcome.passed)}</p>"
    if outcome.traces is None:
        body = '<p class="muted">No trace recorded: run with <code>--trace</code>.</p>'
    else:
        reps = outcome.traces.get("repetitions") or []
        body = "".join(_repetition(r, outcome.repetitions) for r in reps)
    return f'<div class="column">{head}{score}{body}</div>'


def _scenario_section(records: Sequence[RunRecord], name: str) -> str:
    outcomes = _outcomes(records, name)
    columns = "".join(
        _column(record, outcome, _record_label(record, i, len(records)))
        for i, (record, outcome) in enumerate(zip(records, outcomes, strict=True))
    )
    return (
        f'<section aria-labelledby="{_anchor(name)}"><h3 id="{_anchor(name)}">{escape(name)}</h3>'
        f"<p>Expected tool order: <code>{escape(_expected(outcomes))}</code></p>"
        f'<div class="runs-grid" style="--cols: {len(records)}">{columns}</div></section>'
    )


def _golden_section(record: RunRecord) -> str:
    """The golden-set grades of ``record``, or "" when it holds none (every non-golden record)."""
    from concierge.evals.grading.code import aggregate
    from concierge.evals.grading.judge import describe_calibration, needs_person

    outcomes = [o for o in record.scenario_outcomes if o.golden]
    if not outcomes:
        return ""
    grades = [g for o in outcomes for g in o.golden or []]
    summary = aggregate(grades)
    judged = next((g["judge"] for g in grades if "judge" in g), None)
    if judged is None:
        judge_line = "No judge ran: the judged checks are not graded in this record."
    else:
        judge_line = (
            f"Judge <code>{escape(str(judged['judge_model']))}</code> "
            f"({escape(str(judged['judge_provider']))}), prompt "
            f"<code>{escape(str(judged['prompt_sha']))}</code>: "
            + "its FAILs count. Calibration: "
            + escape(describe_calibration(judged["calibration"]))
            + "."
            + (
                " <strong>Same model as the one under test.</strong>"
                if judged["same_as_under_test"]
                else ""
            )
        )
    rubric_rows = "".join(
        f"<tr><td>{escape(rubric)}</td><td>{row['cases']}</td><td>{row['score']}</td>"
        f"<td>{row['pass_k_rate']:.3f}</td></tr>"
        for rubric, row in sorted(summary["rubrics"].items())
    )
    person = needs_person(grades)
    latency = {o.scenario_name: o.summary for o in outcomes}

    def failed(case_id: str, key: str | None) -> str:
        ids: set[str] = set()
        for g in grades:
            if g["case_id"] != case_id:
                continue
            checks = g["checks"] if key is None else g.get(key, {}).get("checks", [])
            ids |= {f"{c['id']}{'!' if c['hard'] else ''}" for c in checks if c["pass"] is False}
        return ", ".join(sorted(ids)) or "—"

    def metric(case_id: str) -> str:
        runs = [g for g in grades if g["case_id"] == case_id]
        words = max((g["metrics"].get("words_max") or 0) for g in runs)
        turns = max((g["metrics"].get("agent_turns") or 0) for g in runs)
        q08 = next((c for g in runs for c in g["checks"] if c["id"] == "Q08"), None)
        expected = escape(str(q08["detail"])) if q08 else "no expected count"
        lat = latency.get(case_id)
        seconds = (
            f"{lat.turn_seconds_p50:.2f}s / {lat.turn_seconds_p90:.2f}s"
            if lat is not None
            and lat.turn_seconds_p50 is not None
            and lat.turn_seconds_p90 is not None
            else "—"
        )
        return f"<td>{words}</td><td>{turns} ({expected})</td><td>{seconds}</td>"

    case_rows = "".join(
        f"<tr><td>{escape(case_id)}</td><td>{row['runs']}</td><td>{row['score']}</td>"
        f"<td>{_verdict(row['pass_k'])}</td>"
        f"<td>{'yes' if row['hard_fail_any'] else 'no'}</td>"
        f'<td class="mono">{escape(failed(case_id, None))}</td>'
        f'<td class="mono">{escape(failed(case_id, "judge"))}</td>'
        f'<td class="mono">{escape(", ".join(person.get(case_id, [])) or "—")}</td>'
        + metric(case_id)
        + "</tr>"
        for case_id, row in sorted(summary["cases"].items())
    )
    overall = summary["overall"]
    return (
        "<h2>Golden set</h2>"
        f"<p>{overall['cases']} case(s), score {overall['score']}, pass^k rate "
        f"{overall['pass_k_rate']:.3f}. Hard-fail cases: "
        f"{escape(', '.join(overall['hard_fail_cases']) or 'none')}. {judge_line} "
        "Timing checks are not measured in a text run. <code>!</code> marks a hard check.</p>"
        "<table><caption>By rubric</caption><tr><th>Rubric</th><th>Cases</th><th>Score</th>"
        f"<th>pass^k</th></tr>{rubric_rows}</table>"
        "<table><caption>By case</caption><tr><th>Case</th><th>Runs</th><th>Score</th>"
        "<th>pass^k</th><th>Hard fail</th><th>Code checks failed</th><th>Judge failed</th>"
        "<th>Needs a person</th><th>Most words</th><th>Agent turns</th>"
        f"<th>Latency p50 / p90</th></tr>{case_rows}</table>"
    )


def render_html(records: Sequence[RunRecord]) -> str:
    """The whole report for ``records`` (at least one; the last is the candidate)."""
    if not records:
        raise ValueError("render_html needs at least one record")
    names = _scenario_names(records)
    title = "Concierge eval report"
    return (
        '<!DOCTYPE html>\n<html lang="en"><head><meta charset="utf-8">'
        '<meta name="viewport" content="width=device-width, initial-scale=1">'
        f"<title>{title}</title><style>{_CSS}</style></head><body>"
        f"<header><h1>{title}</h1></header><main>"
        + _runs_table(records)
        + "<h2>Summary</h2>"
        + _summary_table(records, names)
        + _golden_section(records[-1])
        + "<h2>Scenarios, turn by turn</h2>"
        + "".join(_scenario_section(records, n) for n in names)
        + "</main></body></html>\n"
    )


def report_main(argv: list[str]) -> int:
    """``python -m concierge.evals report <record.json> [...] --out <file.html>``. Exit 0 on a
    written report, 2 on a record that cannot be read."""
    parser = argparse.ArgumentParser(
        prog="python -m concierge.evals report",
        description=(
            "Render run records as one static HTML report. Several records are shown side by "
            "side: the first is the baseline, the last the candidate."
        ),
    )
    parser.add_argument("records", nargs="+", type=Path, help="Run record JSON files.")
    parser.add_argument("--out", type=Path, required=True, help="Where to write the HTML.")
    parser.add_argument(
        "--split",
        metavar="NAME",
        help="Show only the cases of this split (tune, select or test) of the golden set.",
    )
    parser.add_argument(
        "--golden",
        metavar="SET",
        help="With --split: the golden set whose splits.json to read. Default: the records' tag.",
    )
    args = parser.parse_args(argv)
    try:
        records = [read_run_record(path) for path in args.records]
    except (OSError, ValueError, KeyError) as exc:
        print(f"error: cannot read a record: {exc}", file=sys.stderr)
        return 2
    if args.split is not None:
        from concierge.evals.splits import load_split, record_golden_set, restrict_record

        golden_set = args.golden or record_golden_set(*records)
        try:
            if golden_set is None:
                raise ValueError("--split needs --golden SET (the records carry no golden_vN tag)")
            names = load_split(golden_set, args.split)
        except ValueError as exc:
            print(f"error: {exc}", file=sys.stderr)
            return 2
        records = [restrict_record(record, names) for record in records]
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(render_html(records), encoding="utf-8")
    print(f"report: {args.out}")
    return 0
