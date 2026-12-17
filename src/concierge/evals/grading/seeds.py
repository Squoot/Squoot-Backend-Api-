"""Per-case seeds for the golden set: the data a case's "Fixture / setup" column adds to the v3 world.

A case whose fixture text asks for more than the v3 world holds (a rival booking, the caller's own
booking, a waitlist entry, a calendar item, another clock, a changed slot) gets one file,
``golden/<set>/seeds/<CASE-ID>.json``, written by hand from that text and reviewed like code:

    {
      "case_id": "BK-13",
      "fixture": "<the case's Fixture / setup text, verbatim>",
      "clears": {"<a blocker the rules gave the case>": "<why the seed settles it>"},
      "still_needs": ["<what the world still lacks, in words>"],
      "bookings": [{"source": "Mon 20 Jul Marcus: 15:00 taken", "owner": "other", ...}],
      "calendar_items": [...], "waitlist": [...], "slots": [...], "preferences": [...],
      "calendar_removed": [{"source": ..., "title": "Gym", "start_at": "<ISO>"}],
      "locations": [{"source": "20 min drive", "location_id": ..., "position": [lat, lon]}],
      "now": {"source": ..., "at": "<ISO with offset>"},
      "history": {"source": ..., "past_visits": "none"},
      "caller": {"source": ..., "shares_location": false}
                | {"source": ..., "position": [lat, lon], "timezone": "<IANA>"},
      "businesses": [{"placeholder": true, "source": "placeholder, owner approved 2026-12-12",
                      "name": ..., "services": [...], "slots": [...], ...}],
      "notes": ["<anything a reviewer should know: a placeholder time, a delta>"]
    }

``calendar_removed`` takes an item off the base calendar for this case only (CA-03 names three
gym sessions where the base has four); ``locations`` moves an existing site for this case only,
so the schedule check's travel estimate, which comes from coordinates, says what the case says
(CL-06's "20 min drive").

Every planted item names its ``source``: words copied from the case, by default from its fixture
text (``"from": "criteria"`` or ``"turns"`` points at the case's pass criteria or turns, and
``"fixtures_sheet"`` at the workbook's Fixtures sheet). The test suite checks each source is really
there, so no seed invents a fact the case does not state.

The one exception is placeholder data the owner approved (2026-12-12) so a case blocked only on a
missing fact can run: a made-up venue (``businesses``) or a moved visit or clock. Such an item says
so plainly, ``"placeholder": true`` and ``"source": "placeholder, owner approved 2026-12-12"``
(:data:`PLACEHOLDER_SOURCE`), and :func:`placeholders` lists it so ``RUNNABILITY.md`` shows the
owner what to replace. A ``businesses`` item is always a placeholder: the workbook names no venue
it lacks with a menu and slots. ``fixture`` pins the text the seed was
written from: if the owner changes it, the seed stops applying and the case says so.

Seeds are read only by golden runs (``fixture_v3.backend_for`` and ``runnability.scenario_for``);
every other scenario keeps the plain stub.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from concierge.tools.contracts import NO_STAFF_PREFERENCE

#: The seed lists whose items each carry a ``source``.
SEED_LISTS = (
    "bookings",
    "calendar_items",
    "calendar_removed",
    "waitlist",
    "slots",
    "preferences",
    "businesses",
    "locations",
    "staff",
)
#: The seed entries that are one sourced object each.
SEED_SINGLES = ("now", "history", "caller")
SEED_KEYS = frozenset(
    {"case_id", "fixture", "clears", "still_needs", "notes", *SEED_LISTS, *SEED_SINGLES}
)
SOURCE_FIELDS = ("fixture", "criteria", "turns", "fixtures_sheet")
#: The ``source`` of every placeholder item: made-up data the owner approved, to be replaced.
PLACEHOLDER_SOURCE = "placeholder, owner approved 2026-12-12"

_GOLDEN_DIR = Path(__file__).resolve().parent.parent / "golden"


def seed_dir(golden_set: str) -> Path:
    return _GOLDEN_DIR / golden_set / "seeds"


def load_seeds(directory: Path) -> dict[str, dict[str, Any]]:
    """Every seed file in ``directory``, by case id (empty when there is none)."""
    if not directory.is_dir():
        return {}
    found: dict[str, dict[str, Any]] = {}
    for path in sorted(directory.glob("*.json")):
        seed: dict[str, Any] = json.loads(path.read_text(encoding="utf-8"))
        found[seed["case_id"]] = seed
    return found


def load_seed(golden_set: str, case_id: str) -> dict[str, Any] | None:
    path = seed_dir(golden_set) / f"{case_id}.json"
    if not path.is_file():
        return None
    loaded: dict[str, Any] = json.loads(path.read_text(encoding="utf-8"))
    return loaded


def applies(seed: dict[str, Any] | None, case: dict[str, Any]) -> bool:
    """Whether ``seed`` was written from this case's current fixture text."""
    return (
        seed is not None
        and seed.get("case_id") == case["case_id"]
        and seed.get("fixture") == case["fixture"]
    )


def items(seed: dict[str, Any]) -> list[tuple[str, dict[str, Any]]]:
    """Every planted item of ``seed`` as ``(kind, item)``, in file order."""
    found = [(kind, item) for kind in SEED_LISTS for item in seed.get(kind, [])]
    found += [(kind, seed[kind]) for kind in SEED_SINGLES if kind in seed]
    return found


def plants(seed: dict[str, Any]) -> bool:
    """Whether ``seed`` changes the world at all (a seed may only clear a blocker)."""
    return bool(items(seed))


def is_placeholder(item: dict[str, Any]) -> bool:
    return item.get("placeholder") is True


def _describe(kind: str, item: dict[str, Any]) -> str:
    if kind == "businesses":
        services = ", ".join(
            f"{s['service']} {s['duration_minutes']} min ${s['price']:g}" for s in item["services"]
        )
        slots = ", ".join(f"{s['date']} {s['time']}" for s in item.get("slots", []))
        return f"{item['name']} ({item['place']}, {item['city']}; {services}; slots {slots})"
    if kind == "bookings":
        staff = str(item.get("staff_name") or "")
        who = (
            f"with {staff}"
            if staff and staff.casefold() not in NO_STAFF_PREFERENCE
            else f"for {item['service']} at {item.get('location_id') or item['business_id']}"
        )
        return f"a {item.get('status', 'booked')} booking {item['start_at']} {who}"
    if kind == "slots":
        state = "free" if item.get("free") else "taken"
        staff = f" with {item['staff']}" if item.get("staff") else ""
        where = item.get("location_id") or item["business_id"]
        return f"{item['date']} {item.get('time') or 'all day'}{staff} {state} at {where}"
    if kind == "now":
        return f"the clock at {item['at']}"
    return json.dumps({k: v for k, v in item.items() if k not in ("placeholder", "source")})


def placeholders(seed: dict[str, Any]) -> list[str]:
    """Every placeholder item of ``seed``, described for the owner to check or replace."""
    return [
        f"{kind}: {_describe(kind, item)}" for kind, item in items(seed) if is_placeholder(item)
    ]


def summary(seed: dict[str, Any]) -> list[str]:
    """What the seed plants, as the case's own words: one line per distinct source."""
    seen: list[str] = []
    for kind, item in items(seed):
        line = (
            f"{kind}: {_describe(kind, item)} (placeholder)"
            if is_placeholder(item)
            else f"{kind}: {item['source']}"
        )
        if line not in seen:
            seen.append(line)
    return seen


def _source_text(case: dict[str, Any], field: str, sheet_text: str) -> str:
    if field == "fixture":
        return str(case["fixture"])
    if field == "criteria":
        return " · ".join(f"{c['prefix']}: {c['text']}" for c in case["pass_criteria"])
    if field == "turns":
        return " ".join(f"{t['caller']} {t['response']} {t['tools']}" for t in case["turns"])
    return sheet_text


def problems(seed: dict[str, Any], case: dict[str, Any], sheet_text: str = "") -> list[str]:
    """Why ``seed`` is not a faithful seed for ``case`` (empty when it is): unknown keys, a stale
    fixture text, or a planted item whose ``source`` the case does not contain."""
    found = [f"unknown key {k!r}" for k in sorted(set(seed) - SEED_KEYS)]
    if not applies(seed, case):
        found.append("fixture text differs from the case's")
    for kind, item in items(seed):
        source = item.get("source")
        field = item.get("from", "fixture")
        if is_placeholder(item) or source == PLACEHOLDER_SOURCE:
            if not is_placeholder(item) or source != PLACEHOLDER_SOURCE:
                found.append(
                    f"{kind} placeholder must carry placeholder: true and source "
                    f"{PLACEHOLDER_SOURCE!r}"
                )
        elif kind == "businesses":
            found.append("businesses item is not marked as a placeholder")
        elif not isinstance(source, str) or not source.strip():
            found.append(f"{kind} item has no source")
        elif field not in SOURCE_FIELDS:
            found.append(f"{kind} item names an unknown source field {field!r}")
        elif source.casefold() not in _source_text(case, field, sheet_text).casefold():
            found.append(f"{kind} source {source!r} is not in the case's {field}")
    return found
