"""A schedule scan with no time given reads the caller's calendar too (golden CL-03, judged record
of 2026-12-11: "Nothing in your upcoming bookings clashes." against a massage at six on Monday
and dinner with Sam at six on Monday).

``check_schedule_conflicts`` with no ``start_at`` compared the caller's bookings with each other
and nothing else. It now also reads their calendar over their upcoming bookings, behind the
calendar consent read fresh as every calendar read is, and names each booking that overlaps an
event there. Withdrawn, never given or unreadable consent reads nothing of the calendar.
"""

from __future__ import annotations

import json
from datetime import UTC, datetime
from typing import Any

from concierge.config import TIMEZONE_CONFIG_KEY
from concierge.evals.grading.fixture_v3 import GoldenV3Backend
from concierge.tools import build_tools, capabilities
from concierge.tools.backend import StubBackend
from concierge.tools.contracts import DataConsentKind
from concierge.tools.principal import PRINCIPAL_CONFIG_KEY, Principal

USER = Principal(user_id="u1")
NOW = datetime(2026, 7, 17, 0, 0, tzinfo=UTC)
BNE = "Australia/Brisbane"


def _cl03(*, consent: bool = True) -> StubBackend:
    """The CL-03 world (the v3 fixture): a massage Monday 20 July at six, dinner with Sam over
    it, and the gym and yoga that overlap nothing booked."""
    backend = GoldenV3Backend(now=NOW)
    backend.set_data_consent(DataConsentKind.CALENDAR, consent)
    backend.seed_booking(
        owner="caller",
        business_id="biz_mass_1",
        location_id="loc_bne_newfarm",
        service="Massage",
        staff_name="anyone",
        start_at=datetime.fromisoformat("2026-07-20T18:00:00+10:00"),
    )
    backend.seed_calendar_item(
        title="Dinner with Sam",
        start_at=datetime.fromisoformat("2026-07-20T18:00:00+10:00"),
        end_at=datetime.fromisoformat("2026-07-20T20:00:00+10:00"),
    )
    backend.seed_calendar_item(
        title="Gym",
        start_at=datetime.fromisoformat("2026-07-21T18:00:00+10:00"),
        end_at=datetime.fromisoformat("2026-07-21T19:00:00+10:00"),
    )
    backend.seed_calendar_item(
        title="Yoga",
        start_at=datetime.fromisoformat("2026-07-20T07:00:00+10:00"),
        end_at=datetime.fromisoformat("2026-07-20T08:00:00+10:00"),
        weekly=8,
    )
    return backend


async def test_cl03_the_scan_names_the_booking_and_the_event_it_overlaps() -> None:
    backend = _cl03()
    report = await capabilities.check_schedule_conflicts(
        USER, backend, caller_timezone=BNE, now=NOW
    )
    assert report.pairs == []
    assert len(report.event_clashes) == 1
    clash = report.event_clashes[0]
    assert clash["booking"]["service"] == "Massage"
    assert clash["booking"]["business"] == "Kneaded Massage"
    assert clash["booking"]["booking_ref"]
    assert clash["event"]["title"] == "Dinner with Sam"
    assert "six" in clash["event"]["when"]


async def test_the_scan_reads_no_calendar_without_the_consent() -> None:
    backend = _cl03(consent=False)
    report = await capabilities.check_schedule_conflicts(
        USER, backend, caller_timezone=BNE, now=NOW
    )
    assert report.event_clashes == []
    assert backend.calendar_reads == 0, "not one calendar request without the consent"


async def test_with_no_upcoming_booking_the_calendar_is_not_read() -> None:
    backend = StubBackend(now=NOW)
    backend.set_data_consent(DataConsentKind.CALENDAR, True)
    report = await capabilities.check_schedule_conflicts(
        USER, backend, caller_timezone=BNE, now=NOW
    )
    assert report.event_clashes == []
    assert backend.calendar_reads == 0


async def test_an_unreadable_calendar_is_said_never_reported_clear() -> None:
    backend = _cl03()

    async def broken(*args: Any, **kwargs: Any) -> Any:
        raise RuntimeError("calendar down")

    backend.calendar_window = broken  # type: ignore[method-assign]
    report = await capabilities.check_schedule_conflicts(
        USER, backend, caller_timezone=BNE, now=NOW
    )
    assert report.event_clashes == []
    assert report.note is not None and "calendar could not be read" in report.note


async def test_through_the_tool_the_clash_reaches_the_model_without_identifiers() -> None:
    backend = _cl03()
    tool = next(t for t in build_tools(backend) if t.name == "check_schedule_conflicts")
    config: dict[str, Any] = {
        "configurable": {PRINCIPAL_CONFIG_KEY: USER, "thread_id": "cl03", TIMEZONE_CONFIG_KEY: BNE}
    }
    answer = await tool.ainvoke({}, config=config)
    said = answer if isinstance(answer, dict) else json.loads(answer)
    assert said["clash"] is True
    (clash,) = said["calendar_clashes"]
    assert clash["event"]["title"] == "Dinner with Sam"
    assert clash["booking"]["service"] == "Massage"
    assert "booking_ref" not in clash["booking"] and clash["booking"]["ref"].startswith("h_")
    assert "item_id" not in json.dumps(said) and "cal_" not in json.dumps(said)
    assert "calendar" in said["next_step"]
