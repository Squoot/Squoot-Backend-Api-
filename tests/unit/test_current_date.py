"""``current_date`` resolves against a stated zone (FR-004/005/006/007, INV-004).

Covers TC-004, TC-005, TC-006, TC-007, TC-008, TC-020, TC-021 from
``_spec/features/concierge-timezone-correctness/test-cases.md``. The model never picks a
timezone (Constitution P4) — it supplies ``location_id`` or ``area`` as intent, and the
capability layer resolves the zone. Absent both, the source is stated as
``"none_established"`` rather than a silent UTC default (FR-007).
"""

from __future__ import annotations

from datetime import UTC, datetime

import pytest

from concierge.tools import build_tools, capabilities
from concierge.tools.backend import BackendError, StubBackend
from concierge.tools.principal import PRINCIPAL_CONFIG_KEY, Principal

USER = Principal(user_id="u1")


def _tool(name: str):
    return {t.name: t for t in build_tools(StubBackend())}[name]


def _config() -> dict:
    return {"configurable": {PRINCIPAL_CONFIG_KEY: USER}}


# --- TC-004: all four calendar values derive from the stated zone, never hardcoded UTC ----------


async def test_tc004_location_zone_governs_all_four_calendar_values() -> None:
    """TC-004 (FR-004): date/weekday/tomorrow/tomorrow_weekday all derive from the location's
    zone, and no hardcoded ``"UTC"`` is reported when a zone was established.
    """
    now = datetime(2026, 8, 21, 9, 0, tzinfo=UTC)  # a Friday, mid-afternoon in Brisbane
    result = await capabilities.current_date(
        USER, StubBackend(now=now), "loc_bne_valley", None, now=now
    )
    assert result["timezone"] == "Australia/Brisbane"
    assert result["timezone_source"] == "location"
    assert result["date"] == "2026-08-21"
    assert result["weekday"] == "Friday"
    assert result["tomorrow"] == "2026-08-22"
    assert result["tomorrow_weekday"] == "Saturday"
    assert result["iso"]


# --- TC-005: 23:30 UTC is already tomorrow in Brisbane ------------------------------------------


async def test_tc005_late_utc_instant_is_already_tomorrow_in_brisbane() -> None:
    """TC-005 (FR-004 boundary): at 23:30 UTC on Aug 21, Brisbane (UTC+10) is already
    2026-08-22 — a Saturday — one day ahead of the UTC date.
    """
    now = datetime(2026, 8, 21, 23, 30, tzinfo=UTC)
    result = await capabilities.current_date(
        USER, StubBackend(now=now), "loc_bne_valley", None, now=now
    )
    assert now.date().isoformat() == "2026-08-21"  # sanity: UTC's own date is still the 21st
    assert result["date"] == "2026-08-22"
    assert result["weekday"] == "Saturday"
    assert result["tomorrow"] == "2026-08-23"
    assert result["tomorrow_weekday"] == "Sunday"


async def test_tc005_early_utc_instant_agrees_with_brisbane_same_day() -> None:
    """Complement to TC-005: at 00:30 UTC, Brisbane (UTC+10) is 10:30 the SAME UTC calendar
    day, so both clocks agree here — the boundary case is specifically the late-evening one.
    """
    now = datetime(2026, 8, 21, 0, 30, tzinfo=UTC)
    result = await capabilities.current_date(
        USER, StubBackend(now=now), "loc_bne_valley", None, now=now
    )
    assert result["date"] == "2026-08-21"
    assert result["weekday"] == "Friday"


# --- TC-006: location precedence — "tomorrow" resolves against Brisbane, not UTC ----------------


async def test_tc006_established_location_takes_precedence_over_area() -> None:
    """TC-006 (FR-005): when a business location has been established, it governs — even when
    an ``area`` is also supplied, ``location_id`` wins.
    """
    now = datetime(2026, 8, 21, 23, 30, tzinfo=UTC)
    result = await capabilities.current_date(
        USER, StubBackend(now=now), "loc_bne_valley", "London", now=now
    )
    assert result["timezone"] == "Australia/Brisbane"
    assert result["timezone_source"] == "location"
    assert result["date"] == "2026-08-22"


# --- TC-007: no location, only a search area -----------------------------------------------------


async def test_tc007_search_area_governs_when_no_location_established() -> None:
    """TC-007 (FR-006): with no business chosen but a Dubai search area, the date resolves
    against Asia/Dubai.
    """
    now = datetime(2026, 8, 21, 21, 30, tzinfo=UTC)  # already the 22nd in Dubai (UTC+4)
    result = await capabilities.current_date(USER, StubBackend(now=now), None, "Dubai", now=now)
    assert result["timezone"] == "Asia/Dubai"
    assert result["timezone_source"] == "search_area"
    assert result["date"] == "2026-08-22"


@pytest.mark.parametrize(
    "area",
    [
        "brisbane",
        "Fortitude Valley",
        "west end",
        "Sydney",
        "MELBOURNE",
        "Perth",
        "London",
        "dubai",
        "Dubai Marina",
        "New York",
        "warsaw",
    ],
)
async def test_tc007_gazetteer_covers_the_required_areas_case_insensitively(area: str) -> None:
    """TC-007 (FR-006): the gazetteer required by #44 resolves for each named city/suburb,
    case-insensitively.
    """
    now = datetime(2026, 8, 21, 9, 0, tzinfo=UTC)
    result = await capabilities.current_date(USER, StubBackend(now=now), None, area, now=now)
    assert result["timezone_source"] == "search_area"
    assert result["timezone"]


async def test_unknown_area_raises_backend_error_in_recovery_instruction_style() -> None:
    """An unknown area is a ``BackendError`` the tool wrapper surfaces as text (ADR-0008)."""
    with pytest.raises(BackendError) as exc:
        await capabilities.current_date(
            USER, StubBackend(), None, "Atlantis", now=datetime.now(UTC)
        )
    message = str(exc.value)
    assert "Atlantis" in message
    assert "city" in message.lower() or "provider" in message.lower()


# --- TC-008: neither location nor area established → UTC, source stated -------------------------


async def test_tc008_neither_established_falls_back_to_utc_with_source_stated() -> None:
    """TC-008 (FR-007): with neither a business location nor a search area, the date resolves
    against UTC and the source names that fact so the model can state it.
    """
    now = datetime(2026, 8, 21, 9, 0, tzinfo=UTC)
    result = await capabilities.current_date(USER, StubBackend(now=now), None, None, now=now)
    assert result["timezone"] == "UTC"
    assert result["timezone_source"] == "none_established"
    assert result["date"] == "2026-08-21"


# --- TC-020: provenance — the date/weekday always derive from a tz-aware resolution -------------


async def test_tc020_date_and_weekday_are_derived_not_carried_over() -> None:
    """TC-020 (INV-004): a stated date and weekday are always derived from the actual zone in
    use, not carried over from UTC — verified here by using two different instants that fall on
    different UTC calendar days but the SAME Brisbane calendar day, and confirming the result
    only ever tracks Brisbane.
    """
    early = datetime(2026, 8, 20, 20, 0, tzinfo=UTC)  # Brisbane: 2026-08-21, 06:00
    late = datetime(2026, 8, 21, 10, 0, tzinfo=UTC)  # Brisbane: 2026-08-21, 20:00
    backend = StubBackend()
    early_result = await capabilities.current_date(USER, backend, "loc_bne_valley", None, now=early)
    late_result = await capabilities.current_date(USER, backend, "loc_bne_valley", None, now=late)
    assert early_result["date"] == late_result["date"] == "2026-08-21"
    assert early_result["weekday"] == late_result["weekday"] == "Friday"


# --- TC-021: DST transitions in Europe/London keep the calendar correct -------------------------


async def test_tc021_spring_forward_transition_keeps_calendar_correct() -> None:
    """TC-021 (INV-004, DST): 2026-03-29 is the Europe/London spring-forward day (clocks go
    01:00 -> 02:00 GMT->BST). The calendar date/weekday must stay correct on both sides even as
    the UTC offset shifts from +0 to +1.
    """
    before = datetime(2026, 3, 29, 0, 30, tzinfo=UTC)  # 00:30 GMT, still the 29th locally
    after = datetime(2026, 3, 29, 23, 30, tzinfo=UTC)  # 00:30 BST on the 30th locally
    backend = StubBackend()

    result_before = await capabilities.current_date(USER, backend, None, "London", now=before)
    assert result_before["date"] == "2026-03-29"
    assert result_before["weekday"] == "Sunday"

    result_after = await capabilities.current_date(USER, backend, None, "London", now=after)
    assert result_after["date"] == "2026-03-30"
    assert result_after["weekday"] == "Monday"


async def test_tc021_fall_back_transition_keeps_calendar_correct() -> None:
    """TC-021 (INV-004, DST): 2026-10-25 is the Europe/London fall-back day (clocks go
    02:00 -> 01:00 BST->GMT). The calendar date/weekday must stay correct across it too, with
    the offset shifting from +1 back to +0.
    """
    before = datetime(2026, 10, 24, 23, 30, tzinfo=UTC)  # 00:30 BST on the 25th locally
    after = datetime(2026, 10, 25, 23, 30, tzinfo=UTC)  # 23:30 GMT, still the 25th locally
    backend = StubBackend()

    result_before = await capabilities.current_date(USER, backend, None, "London", now=before)
    assert result_before["date"] == "2026-10-25"
    assert result_before["weekday"] == "Sunday"

    result_after = await capabilities.current_date(USER, backend, None, "London", now=after)
    assert result_after["date"] == "2026-10-25"
    assert result_after["weekday"] == "Sunday"


# --- the tool wrapper: signature, delegation, fail-closed, error propagation --------------------


async def test_tool_delegates_to_capability_with_location_id() -> None:
    now = datetime(2026, 8, 21, 23, 30, tzinfo=UTC)
    backend = StubBackend(now=now)
    tool = {t.name: t for t in build_tools(backend)}["current_date"]
    result = await tool.ainvoke({"location_id": "loc_bne_valley"}, config=_config())
    assert result["timezone"] == "Australia/Brisbane"
    assert result["timezone_source"] == "location"
    # The tool itself must not inject `now` — it lets the capability use the real clock. We only
    # assert the zone/source resolution path here since the wall clock is not injectable via the
    # tool; the calendar-value correctness is proven at the capability level above.


async def test_tool_delegates_to_capability_with_area() -> None:
    backend = StubBackend()
    tool = {t.name: t for t in build_tools(backend)}["current_date"]
    result = await tool.ainvoke({"area": "Dubai"}, config=_config())
    assert result["timezone"] == "Asia/Dubai"
    assert result["timezone_source"] == "search_area"


async def test_tool_falls_back_to_none_established_with_neither_arg() -> None:
    backend = StubBackend()
    tool = {t.name: t for t in build_tools(backend)}["current_date"]
    result = await tool.ainvoke({}, config=_config())
    assert result["timezone"] == "UTC"
    assert result["timezone_source"] == "none_established"


async def test_tool_fails_closed_without_a_verified_principal() -> None:
    tool = {t.name: t for t in build_tools(StubBackend())}["current_date"]
    with pytest.raises(PermissionError):
        await tool.ainvoke({}, config={"configurable": {}})


async def test_tool_returns_backend_error_as_text_for_unknown_area() -> None:
    """A ``BackendError`` from the area lookup propagates to the tool as text, matching the
    ``except (BackendError, ToolDisabledError)`` pattern used by the other tools.
    """
    tool = {t.name: t for t in build_tools(StubBackend())}["current_date"]
    result = await tool.ainvoke({"area": "Atlantis"}, config=_config())
    assert isinstance(result, str)
    assert "Atlantis" in result


async def test_tool_returns_backend_error_as_text_for_unknown_location() -> None:
    tool = {t.name: t for t in build_tools(StubBackend())}["current_date"]
    result = await tool.ainvoke({"location_id": "loc_does_not_exist"}, config=_config())
    assert isinstance(result, str)


async def test_location_id_is_not_a_model_visible_identity_argument() -> None:
    """The model supplies intent only — ``location_id``/``area``/``business_id`` are business and
    search intent, never identity, so this does not violate the "identity is never an LLM
    argument" rule.

    ``business_id`` joined the allowed set when the real backend's zone lookup began taking the
    owning business: its only profile route is business-keyed, and passing the location id there
    404'd for every business whose two ids differ. It is the same CATEGORY of argument as
    ``location_id`` — which shop, not who is asking — and arrives as a handle like every other
    identifier the model handles. The list stays exhaustive on purpose: identity must fail this
    assertion if it is ever added here.
    """
    tool = {t.name: t for t in build_tools(StubBackend())}["current_date"]
    assert set(tool.args) <= {"location_id", "area", "business_id"}
    assert "config" not in tool.args
    assert "principal" not in tool.args
    # The rule this guard actually protects: no identity argument, under any spelling.
    assert not {"user_id", "principal", "access_token", "customer_id"} & set(tool.args)


# --- prompt: the FR-007 rule is present in the shared prefix ------------------------------------


def test_prompt_states_the_fr007_rule_for_unestablished_zone() -> None:
    """FR-007: when neither location nor area is established, the prompt must instruct the
    model to state which timezone the date was resolved in (``none_established``).
    """
    from concierge.brain.prompts import CONCIERGE_SYSTEM_PROMPT

    prompt = CONCIERGE_SYSTEM_PROMPT.lower()
    assert "none_established" in prompt
    assert "never guess a date or a weekday" in prompt
