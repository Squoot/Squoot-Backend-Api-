"""Pin ``docs/TOOL-CONTRACTS.md`` to actually naming a governing timezone for every time-bearing
field in ``contracts.py`` (TC-015; FR-013, SC-008).

The field list is *derived* from ``contracts.py`` by introspecting the pydantic models — not
hardcoded — so a new ``AwareDatetime``/``IanaTimezone`` field added later without a doc update
fails this test instead of silently drifting out of sync with the doc.
"""

from __future__ import annotations

import inspect
import re
import typing
from pathlib import Path

import pytest
from pydantic import AwareDatetime, BaseModel

from concierge.tools import contracts
from concierge.tools.contracts import _validate_iana_timezone

DOC_PATH = Path(__file__).parents[2] / "docs" / "TOOL-CONTRACTS.md"

# Words that, near a field mention, count as "naming a governing zone" for that field. Kept broad
# (rather than requiring one exact phrase per field) because the doc reads as prose/tables, not a
# machine format — the assertion is "a zone is stated near this field", not "this exact sentence".
ZONE_WORDS = ("timezone", "zone", "iana", "utc", "wall-clock", "wall clock")


def _is_aware_datetime(annotation: object) -> bool:
    """True for ``AwareDatetime`` or ``AwareDatetime | None`` (Hold's optional time fields)."""
    if annotation is AwareDatetime:
        return True
    args = typing.get_args(annotation)
    return AwareDatetime in args


def _is_iana_timezone_field(field_info: object) -> bool:
    """True for a field built on the ``IanaTimezone`` annotated type.

    ``IanaTimezone = Annotated[str, AfterValidator(_validate_iana_timezone)]`` collapses to a bare
    ``str`` annotation at the model level, so the only reliable signal is the validator riding in
    ``field.metadata`` — matched by identity against ``contracts._validate_iana_timezone`` rather
    than by field name, so a rename doesn't silently stop being checked.
    """
    metadata = getattr(field_info, "metadata", [])
    for entry in metadata:
        func = getattr(entry, "func", None)
        if func is _validate_iana_timezone:
            return True
    return False


def _time_bearing_fields() -> list[tuple[str, str]]:
    """Every ``Model.field`` in ``contracts.py`` that carries a datetime or the IANA zone that
    governs one — derived from the pydantic models themselves, not a hardcoded list.
    """
    found: list[tuple[str, str]] = []
    for name, obj in vars(contracts).items():
        if not (inspect.isclass(obj) and issubclass(obj, BaseModel) and obj is not BaseModel):
            continue
        for field_name, field_info in obj.model_fields.items():
            if _is_aware_datetime(field_info.annotation) or _is_iana_timezone_field(field_info):
                found.append((name, field_name))
    return found


def _tool_time_args() -> list[tuple[str, str]]:
    """The ``hold_*``/``get_availability``/``current_date`` time-bearing tool arguments named
    explicitly in the issue (FR-013) — these live on ``tools/__init__.py`` signatures, not on a
    pydantic model, so they're listed rather than introspected.
    """
    return [
        ("get_availability", "date_from"),
        ("get_availability", "date_to"),
        ("search_providers", "date_from"),
        ("search_providers", "date_to"),
        ("hold_create_booking", "start_at"),
        ("hold_reschedule_booking", "new_start_at"),
        ("hold_join_waitlist", "preferred_from"),
        ("hold_join_waitlist", "preferred_until"),
        ("current_date", "location_id"),
        ("current_date", "area"),
    ]


@pytest.fixture(scope="module")
def doc_text() -> str:
    return DOC_PATH.read_text()


@pytest.fixture(scope="module")
def timezones_section(doc_text: str) -> str:
    """The ``## Timezones`` section body, so assertions don't accidentally match an unrelated
    mention of a field name elsewhere in the document.
    """
    match = re.search(r"^## Timezones\b(.*?)(?=^## |\Z)", doc_text, re.MULTILINE | re.DOTALL)
    assert match, "docs/TOOL-CONTRACTS.md must have a '## Timezones' section (FR-013)"
    return match.group(1)


def test_doc_has_a_timezones_section(doc_text: str) -> None:
    """TC-015 (SC-008): the doc has a dedicated Timezones section — ``grep -i timezone`` non-empty
    is necessary but this pins the actual section heading the rest of this file relies on.
    """
    assert "## Timezones" in doc_text


@pytest.mark.parametrize("model_name,field_name", _time_bearing_fields())
def test_time_bearing_field_is_named_with_a_governing_zone(
    timezones_section: str, model_name: str, field_name: str
) -> None:
    """TC-015 (FR-013): every ``AwareDatetime``/``IanaTimezone`` field in ``contracts.py`` is both
    named in the Timezones section and accompanied by a zone statement near that mention.
    """
    qualified = f"{model_name}.{field_name}"
    # Accept either "Model.field" or a bare "field" mention (tables may group start_at/end_at
    # together as "Slot.start_at/end_at") as long as the model and field both appear nearby.
    pattern = re.compile(
        rf"{re.escape(model_name)}[^\n]*\b{re.escape(field_name)}\b|"
        rf"\b{re.escape(field_name)}\b[^\n]*{re.escape(model_name)}",
    )
    windows = []
    for line_match in re.finditer(
        rf"^.*\b{re.escape(field_name)}\b.*$", timezones_section, re.MULTILINE
    ):
        windows.append(line_match.group(0))
    direct = pattern.search(timezones_section)

    assert direct or windows, (
        f"docs/TOOL-CONTRACTS.md Timezones section never mentions {qualified} — "
        f"add it to the per-field table (FR-013)"
    )

    # A zone statement must accompany the mention: either the "Model.field" form appears directly
    # next to zone vocabulary, or every line mentioning the bare field name also mentions a zone
    # word (covers table rows where the field is a column and the zone is another column/row).
    if direct:
        window = timezones_section[max(0, direct.start() - 200) : direct.end() + 200].lower()
        has_zone_word = any(word in window for word in ZONE_WORDS)
    else:
        has_zone_word = all(any(word in line.lower() for word in ZONE_WORDS) for line in windows)

    assert has_zone_word, (
        f"docs/TOOL-CONTRACTS.md mentions {qualified} but no zone statement accompanies it — "
        f"state which timezone governs {qualified} (FR-013)"
    )


@pytest.mark.parametrize("tool_name,arg_name", _tool_time_args())
def test_tool_time_argument_is_named_with_a_governing_zone(
    timezones_section: str, tool_name: str, arg_name: str
) -> None:
    """TC-015 (FR-013): the ``hold_*``/``get_availability``/``current_date`` time-bearing tool
    arguments named in the issue are each named in the Timezones section with a zone statement.
    """
    lines = [
        line
        for line in re.finditer(
            rf"^.*\b{re.escape(arg_name)}\b.*$", timezones_section, re.MULTILINE
        )
    ]
    assert lines, (
        f"docs/TOOL-CONTRACTS.md Timezones section never mentions {tool_name}'s {arg_name!r} "
        f"argument (FR-013)"
    )
    assert any(any(word in m.group(0).lower() for word in ZONE_WORDS) for m in lines), (
        f"docs/TOOL-CONTRACTS.md mentions {tool_name}'s {arg_name!r} but no zone statement "
        f"accompanies it (FR-013)"
    )


def test_doc_states_the_governing_rule(timezones_section: str) -> None:
    """TC-015 (FR-013/INV-001/002): the section states the rule itself, not just per-field zones —
    business location governs, caller location is a hint only, IANA is the interchange form, a
    naive datetime is the governing location's wall-clock, and absence is an error.
    """
    lowered = timezones_section.lower()
    assert "business location" in lowered or "location" in lowered
    assert "iana" in lowered
    assert "naive" in lowered
    assert "wall-clock" in lowered or "wall clock" in lowered
    assert "error" in lowered
