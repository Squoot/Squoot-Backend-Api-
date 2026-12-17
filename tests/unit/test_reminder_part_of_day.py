"""A reminder for a part of the day is saved at a picked time (golden round 5, fix list FX-17
tool half; CA-10).

CA-10 round 5: "Remind me to buy milk this evening." The tool refused with "a reminder needs a
time. Ask the caller what time to remind them", and the agent asked "What time this evening?". The
case wants a time picked and said ("Done, I'll remind you at 6."). The refusal now tells the model
to pick one for a part of the day the caller named (morning 09:00, afternoon 15:00, evening
18:00), save it and say it, and to ask only when the caller gave no time words at all.
"""

from __future__ import annotations

from datetime import UTC, datetime
from typing import Any

import pytest
from langchain_core.messages import AIMessage, HumanMessage, ToolMessage
from langgraph.checkpoint.memory import InMemorySaver

from concierge.brain.graph import build_graph
from concierge.config import TIMEZONE_CONFIG_KEY
from concierge.tools import capabilities
from concierge.tools.backend import BackendError, StubBackend
from concierge.tools.contracts import DataConsentKind
from concierge.tools.principal import PRINCIPAL_CONFIG_KEY, Principal
from tests.unit.test_conflict_check_calendar_events import ReadingModel, _call

NOW = datetime(2026, 7, 17, 0, 0, tzinfo=UTC)  # Friday 10:00 in Brisbane
USER = Principal(user_id="u1")
TODAY = "2026-07-17"
MILK = {"kind": "reminder", "title": "Buy milk", "day": TODAY}


async def test_the_refusal_says_to_pick_a_time_for_a_part_of_the_day() -> None:
    backend = StubBackend(now=NOW)
    backend.set_data_consent(DataConsentKind.CALENDAR, True)
    with pytest.raises(BackendError) as refused:
        await capabilities.add_calendar_item(
            USER,
            backend,
            kind="reminder",
            title="Buy milk",
            day=datetime(2026, 7, 17).date(),
            caller_timezone="Australia/Brisbane",
            now=NOW,
        )
    text = str(refused.value)
    assert text.startswith("Not saved: a reminder needs a time.")
    assert "evening 18:00" in text and "morning 09:00" in text and "afternoon 15:00" in text
    assert "say the time you chose" in text
    assert "only when they gave no time" in text


async def test_ca10_this_evening_is_saved_at_six_through_the_graph() -> None:
    backend = StubBackend(now=NOW)
    backend.set_data_consent(DataConsentKind.CALENDAR, True)
    model = ReadingModel(
        [
            _call("add_calendar_item", "call_1", **MILK),
            _call("add_calendar_item", "call_2", **{**MILK, "due": "18:00"}),
            AIMessage(content="Done, I'll remind you at six."),
        ]
    )
    graph = build_graph(backend, checkpointer=InMemorySaver(), model_factory=lambda t, x: model)
    config: dict[str, Any] = {
        "configurable": {
            PRINCIPAL_CONFIG_KEY: USER,
            "thread_id": "u1:ca10",
            TIMEZONE_CONFIG_KEY: "Australia/Brisbane",
        }
    }
    final = await graph.ainvoke(
        {
            "messages": [HumanMessage(content="Remind me to buy milk this evening.")],
            "pending_confirmation": None,
        },
        config=config,
    )
    answers = [m for m in final["messages"] if isinstance(m, ToolMessage)]
    assert "evening 18:00" in str(answers[0].content), "the refusal told it to pick"
    assert not str(answers[1].content).startswith("Not saved"), answers[1].content
    assert "__interrupt__" not in final, "a calendar write needs no yes (G-D24)"
    assert "six" in str(final["messages"][-1].content)
    assert len(model.seen) == 3
