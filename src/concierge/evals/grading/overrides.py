"""Owner overrides for the golden set: a decision the owner made after the workbook was written.

The owner's workbook is the eval truth, and its text is never edited in place. When the owner
decides a case should follow another rule (CL-01: a calendar clash only warns), the decision goes
in one reviewed file, ``golden/<set>/overrides.json``, and the importer and ``golden regenerate``
apply it on top of the workbook text:

    {
      "about": "<what this file is>",
      "cases": {
        "CL-01": [
          {
            "field": "must_never",
            "workbook": ["Hold over a clash", "offer more than 2 times"],
            "value": ["Commit over the calendar clash without naming it first", ...],
            "source": "owner decision 2026-12-12",
            "reason": "<why, in a sentence>"
          }
        ]
      }
    }

Each entry replaces one field of the case (:data:`FIELDS`). ``workbook`` pins the workbook text
it replaces, word for word (``null`` when it adds a field the case lacks): if the owner later
changes that text, the override stops applying and :func:`problems` says so, as a seed does.
Every entry names its ``source`` and ``reason``.

``cases.json`` holds the case as overridden, so everything that reads it (the answer keys,
``checks.csv``, the scenarios, the judge, the code grader) sees the decision. The workbook text is
kept beside it: the case's ``owner_overrides`` lists every field replaced, with the workbook's
own value, the source and the reason. :func:`workbook_case` gives that text back, so applying the
overrides again (``golden regenerate``) starts from the workbook, never from a previous override.
"""

from __future__ import annotations

import copy
import json
from pathlib import Path
from typing import Any

FILENAME = "overrides.json"
#: The case fields an override may replace or add.
FIELDS = frozenset({"scenario", "path", "turns", "must_never", "pass_criteria"})
#: Where a case records what was overridden, with the workbook's own value.
RECORD_KEY = "owner_overrides"
_ENTRY_KEYS = frozenset({"field", "workbook", "value", "source", "reason"})


def load_overrides(directory: Path) -> dict[str, list[dict[str, Any]]]:
    """``overrides.json`` in ``directory``, by case id (empty when there is none)."""
    path = directory / FILENAME
    if not path.is_file():
        return {}
    loaded: dict[str, Any] = json.loads(path.read_text(encoding="utf-8"))
    cases: dict[str, list[dict[str, Any]]] = loaded.get("cases", {})
    return cases


def _comparable(field: str, value: Any) -> Any:
    """A field's value as the pin compares it: pass criteria by prefix and text only (the check id
    is derived from them)."""
    if field == "pass_criteria" and isinstance(value, list):
        return [{"prefix": c.get("prefix", ""), "text": c.get("text", "")} for c in value]
    return value


def workbook_case(case: dict[str, Any]) -> dict[str, Any]:
    """``case`` with every recorded override undone: the workbook's own text."""
    restored = copy.deepcopy(case)
    for record in reversed(restored.pop(RECORD_KEY, [])):
        if record["workbook"] is None:
            restored.pop(record["field"], None)
        else:
            restored[record["field"]] = copy.deepcopy(record["workbook"])
    return restored


def applies(entry: dict[str, Any], case: dict[str, Any]) -> bool:
    """Whether ``entry`` was written against this case's workbook text."""
    field = entry.get("field")
    if field not in FIELDS:
        return False
    current = _comparable(field, case.get(field))
    return bool(_comparable(field, entry.get("workbook")) == current)


def apply(case: dict[str, Any], entries: list[dict[str, Any]]) -> dict[str, Any]:
    """The case as the owner decided: the workbook text (:func:`workbook_case`) with every entry
    that still applies, each recorded under :data:`RECORD_KEY`. Pure; idempotent."""
    result = workbook_case(case)
    records = []
    for entry in entries:
        if not applies(entry, result):
            continue
        field = entry["field"]
        records.append(
            {
                "field": field,
                "workbook": copy.deepcopy(result.get(field)),
                "source": entry["source"],
                "reason": entry["reason"],
            }
        )
        result[field] = copy.deepcopy(entry["value"])
    if records:
        result[RECORD_KEY] = records
    return result


def problems(entries: list[dict[str, Any]], case: dict[str, Any] | None) -> list[str]:
    """Why ``entries`` are not faithful overrides of ``case`` (empty when they are): no such case,
    an unknown key or field, no source or reason, or a workbook pin the case's text no longer
    matches (the override has stopped applying)."""
    if case is None:
        return ["no such case"]
    found: list[str] = []
    workbook = workbook_case(case)
    fields = [str(e.get("field")) for e in entries]
    found += [
        f"field {f!r} is overridden twice" for f in sorted(set(fields)) if fields.count(f) > 1
    ]
    for entry in entries:
        field = entry.get("field")
        found += [f"{field}: unknown key {k!r}" for k in sorted(set(entry) - _ENTRY_KEYS)]
        if field not in FIELDS:
            found.append(f"field {field!r} cannot be overridden")
            continue
        for key in ("source", "reason"):
            if not str(entry.get(key) or "").strip():
                found.append(f"{field}: no {key}")
        if "value" not in entry:
            found.append(f"{field}: no value")
        if not applies(entry, workbook):
            found.append(f"{field}: the workbook text differs from the override's pin")
    return found
