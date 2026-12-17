"""Golden CQ-02 (judged record ``99dbd1af0f55``): "Book my usual haircut Monday at 3, and remind
me to buy flowers before dinner with Sam, and what's the price again?".

Two defects in the trace:

1. The reply after the commit was 49 words, and the shorten pass skipped it because it reported a
   write: "Your haircut is booked: Men's Haircut with Marcus at Sharp and Co on Monday at three, 65
   dollars. For the reminder — you already have "Dinner with Sam" in your Personal calendar on
   Monday from six to eight. Is my flower reminder the same thing, or a new one?". The pass now
   runs on a write report too, and its rewrite is kept only when it keeps the words that say what
   was done (booked, cancelled, on the waitlist…) and the committed facts (service, venue, staff,
   day, time): the subset check plus a required-words check.
2. The reminder was deferred: ``add_calendar_item`` answered "possible_duplicate" because "Buy
   flowers before dinner with Sam" contains "Dinner with Sam". A title that names another item
   only as its anchor ("before …", "after …") is not that item.
"""

from __future__ import annotations

import json
from collections.abc import Iterator
from datetime import UTC, datetime
from typing import Any

import pytest
from langchain_core.messages import AIMessage, ToolMessage
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.types import Command

from concierge.brain.graph import build_graph
from concierge.brain.spoken import SHORTEN_MARK, shorter_reply_kept
from concierge.config import get_settings
from concierge.tools.backend import StubBackend
from concierge.tools.capabilities import _similar_titles
from concierge.tools.principal import PRINCIPAL_CONFIG_KEY

from ._caller_picked import caller_picked
from .test_calendar_write_accuracy import FakeSquoot, _config, _invoke, _local, _row
from .test_spoken_shorten import NAMES, USER, _Model

CQ02_REPORT = (
    "Your haircut is booked: Men's Haircut with Marcus at Sharp and Co on Monday at three, 65 "
    'dollars. For the reminder — you already have "Dinner with Sam" in your Personal calendar on '
    "Monday from six to eight. Is my flower reminder the same thing, or a new one?"
)
NAMES_CQ02 = NAMES | {"Marcus", "Dinner", "Sam", "Personal"}


@pytest.fixture
def flags(monkeypatch: pytest.MonkeyPatch) -> Iterator[pytest.MonkeyPatch]:
    get_settings.cache_clear()
    yield monkeypatch
    get_settings.cache_clear()


# --- 1. The shorten pass on a write report ------------------------------------------------------


def test_a_report_rewrite_keeping_what_was_done_and_its_facts_is_kept() -> None:
    rewrite = (
        "Booked: Men's Haircut with Marcus at Sharp and Co, Monday at three. Is the flower "
        "reminder new, or your dinner with Sam?"
    )
    assert len(CQ02_REPORT.split()) == 49
    assert shorter_reply_kept(CQ02_REPORT, rewrite, NAMES_CQ02, wrote=True)


@pytest.mark.parametrize(
    ("rewrite", "why"),
    [
        (
            "Men's Haircut with Marcus at Sharp and Co, Monday at three. Is the flower reminder "
            "new?",
            "the word that says it was done is gone",
        ),
        (
            "Booked: Men's Haircut at Sharp and Co on Monday. Is the flower reminder new?",
            "the committed time and staff member are gone",
        ),
        (
            "Booked with Marcus at Sharp and Co, Monday at three. Is the flower reminder new?",
            "the committed service is gone",
        ),
    ],
)
def test_a_report_rewrite_that_drops_what_was_done_or_a_committed_fact_is_refused(
    rewrite: str, why: str
) -> None:
    assert not shorter_reply_kept(CQ02_REPORT, rewrite, NAMES_CQ02, wrote=True), why


def test_an_honest_not_is_required_too() -> None:
    draft = (
        "I couldn't confirm the booking: the line dropped, so the outcome is unknown. Your Men's "
        "Haircut with Marcus at Sharp and Co on Monday at three may or may not be in. Check the "
        "app?"
    )
    shorter = (
        "Your Men's Haircut with Marcus at Sharp and Co, Monday at three, is booked. Check the app?"
    )
    assert not shorter_reply_kept(draft, shorter, NAMES_CQ02, wrote=True)


async def test_the_report_of_a_write_gets_one_rewrite_and_keeps_it(
    flags: pytest.MonkeyPatch,
) -> None:
    flags.setenv("CONCIERGE_SPOKEN_REPLIES_ENABLED", "true")
    slot = datetime(2026, 7, 20, 5, 0, tzinfo=UTC)  # 3pm in Brisbane
    hold = {
        "name": "hold_create_booking",
        "args": {
            "business_id": "biz_salon_1",
            "location_id": "loc_bne_valley",
            "service": "Men's Haircut",
            "staff_name": "Marcus",
            "start_at": slot.isoformat(),
        },
        "id": "c_hold",
        "type": "tool_call",
    }
    short = (
        "Booked: Men's Haircut with Marcus at Sharp and Co, Monday at three. Is the flower "
        "reminder new, or your dinner with Sam?"
    )
    model = _Model([AIMessage(content="", tool_calls=[hold]), AIMessage(content=CQ02_REPORT)])
    model.rewrite = short
    graph = build_graph(
        StubBackend(now=datetime(2026, 7, 17, tzinfo=UTC)),
        checkpointer=InMemorySaver(),
        model_factory=model.factory,
    )
    config: dict[str, Any] = {"configurable": {PRINCIPAL_CONFIG_KEY: USER, "thread_id": "cq02"}}
    held = await graph.ainvoke({"messages": caller_picked(hold)}, config=config)
    assert "__interrupt__" in held
    done = await graph.ainvoke(Command(resume={"confirmed": True}), config=config)
    assert any(isinstance(m, ToolMessage) and m.name == "confirm_hold" for m in done["messages"])
    final = done["messages"][-1]
    assert final.content == short
    assert final.additional_kwargs[SHORTEN_MARK]["kept"] is True
    assert (model.agent_calls, model.shorten_calls) == (2, 1)


# --- 2. The reminder is not taken for the dinner it is anchored to ------------------------------


@pytest.mark.parametrize(
    ("new", "there", "same"),
    [
        ("Buy flowers before dinner with Sam", "Dinner with Sam", False),
        ("Pick up cake after the school concert", "School concert", False),
        ("Concert", "School concert", True),
        ("Ella swim lesson", "Swim class Ella", True),
        ("Dinner with Sam", "Dinner with Sam", True),
    ],
)
def test_a_title_naming_another_only_as_its_anchor_is_not_a_duplicate(
    new: str, there: str, same: bool
) -> None:
    assert _similar_titles(new, there) is same


async def test_cq02_the_flowers_reminder_is_saved_beside_the_dinner() -> None:
    day = "2026-11-20"
    fake = FakeSquoot(
        existing=[_row("Dinner with Sam", _local(day, "18:00"), _local(day, "20:00"))]
    )
    args = {"kind": "reminder", "title": "Buy flowers before dinner with Sam", "day": day}
    result = await _invoke(fake, {**args, "due": "17:30"}, _config())
    assert len(fake.writes()) == 1, result
    assert "possible_duplicate" not in result
    assert json.loads(result)["title"] == "Buy flowers before dinner with Sam"
