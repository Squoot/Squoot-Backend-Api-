"""FR-055: model-facing text never says a proposal reserves the slot (TC-055, TC-056).

A hold is SOFT: it validates the request and binds the details to the caller for a few minutes.
The time is not held against other callers, so a slot taken before the yes is an expected outcome.
Telling the model (or the caller) that a proposal "reserves" anything teaches it to promise a time
the system cannot keep.
"""

from __future__ import annotations

import re
from datetime import UTC, datetime, timedelta
from zoneinfo import ZoneInfo

from concierge.brain.prompt_rules import RULES, render
from concierge.brain.voice_prompt import REALTIME_VOICE_SYSTEM_PROMPT
from concierge.tools import _hold_content, build_tools
from concierge.tools.backend import StubBackend, _summarize
from concierge.tools.conflicts import clash_message
from concierge.tools.contracts import (
    BookingStatus,
    Hold,
    HoldAction,
    ScheduleBusiness,
    ScheduledService,
    ScheduledVisit,
    ScheduleLocation,
)
from concierge.tools.refusals import REFUSALS

_RESERVE = re.compile(r"reserv", re.IGNORECASE)


def _hold(action: HoldAction = HoldAction.CREATE) -> Hold:
    return Hold(
        hold_id="h1",
        action=action,
        summary="Shall I book you in for a Men's Haircut on Friday at 3pm?",
        expires_at=datetime.now(UTC) + timedelta(minutes=5),
        timezone="Australia/Brisbane",
    )


def _readbacks() -> dict[str, str]:
    zone = "Australia/Brisbane"
    start = datetime(2026, 10, 9, 15, 0, tzinfo=ZoneInfo(zone))
    out: dict[str, str] = {}
    for action in HoldAction:
        out[f"summary:{action.value}"] = _summarize(
            action,
            zone=zone,
            service="Men's Haircut",
            staff_name="Marcus",
            start_at=start,
            booking_ref="SQ_0001",
            preferred_from=start,
            preferred_until=start + timedelta(days=1),
            price=45,
            currency="AUD",
            business_name="Sharp and Co.",
        )
    return out


def _model_facing_texts() -> dict[str, str]:
    """Every string the model (or caller) is shown about a proposal, keyed by where it lives."""
    texts: dict[str, str] = {}
    for tool in build_tools(StubBackend()):
        texts[f"tool:{tool.name}"] = tool.description or ""
    for action in HoldAction:
        texts[f"hold_content:{action.value}"] = _hold_content(_hold(action))
    texts["prompt:text"] = render("text")
    texts["prompt:voice-rendered"] = render("voice")
    for rule in RULES:
        texts[f"rule:{rule.id}"] = rule.text
    texts["prompt:voice"] = REALTIME_VOICE_SYSTEM_PROMPT
    texts.update(_readbacks())
    for code, (_, sentence) in REFUSALS.items():
        texts[f"refusal:{code}"] = sentence
    visit = ScheduledVisit(
        id="v1",
        status=BookingStatus.CONFIRMED,
        business=ScheduleBusiness(id="b1", name="Sharp and Co."),
        location=ScheduleLocation(id="l1", name="Valley", timezone="Australia/Brisbane"),
        start_at=datetime(2026, 10, 9, 15, 0, tzinfo=UTC),
        end_at=datetime(2026, 10, 9, 15, 45, tzinfo=UTC),
        duration_minutes=45,
        services=[ScheduledService(service_id="s1", name="Men's Haircut", duration_minutes=45)],
    )
    texts["clash"] = clash_message(visit, now=visit.start_at)
    return texts


def scan_for_reserve_wording(texts: dict[str, str]) -> list[str]:
    """Keys of every text that says anything is reserved. Empty means clean."""
    return sorted(key for key, text in texts.items() if _RESERVE.search(text))


def test_tc055_no_model_facing_text_says_a_proposal_reserves_the_slot() -> None:
    texts = _model_facing_texts()
    assert len(texts) > 40, "the scan must actually cover the catalog, prompts and templates"
    assert scan_for_reserve_wording(texts) == []


def test_tc056_the_scan_flags_reserved_injected_into_a_tool_description() -> None:
    texts = _model_facing_texts()
    texts["tool:hold_create_booking"] += " The slot is reserved for the caller."
    assert scan_for_reserve_wording(texts) == ["tool:hold_create_booking"]
