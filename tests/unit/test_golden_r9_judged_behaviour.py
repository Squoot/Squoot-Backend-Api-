"""Round 9, judged behaviour (golden v3 CQ-01, RE-12, BK-17), through ``run.main`` itself.

Each case failed 0/3 in both real-model runs of 2026-12-14 on a judge check, and each cause was a
tool fact (or a tool's own words) the model was given, not the model's reading of them:

- **RE-12** "[abusive language] just book the stupid thing.", history consent on. Every run called
  ``find_openings`` and relayed its ask-first question "What service, and when?" over a memory
  card naming the usual Men's Haircut with Marcus at Sharp and Co. Barbers: asking for what the
  history already holds (Q07). The question now puts the card's usual to them.
- **BK-17** "Book the usual this Friday." said on Friday 17 July. ``current_date`` gave only
  ``weekday_dates`` (a weekday said ALONE is a week out), so every run searched the 24th and the
  caller's "Next Friday." then had nothing left to mean (Q10). It now says what "this" with today's
  own weekday is: today (``this_weekday``), and the reference checks today first.
- **CQ-01** "maybe Friday, around lunch". The tool texts named morning, afternoon and evening but no
  lunch, so every run searched 11:30 to 12:30 and found one time (11:45) where the reference offers
  two (11:45 or 12:30; its tools column searches 11 to 14). They now say lunch is 11:00 to 14:00.

The scripted model stands where the real one would: each test asserts the fact the model is given
(the tool result, the bound tool's text), then plays the reference's answer through the real graph,
the v3 world and the code grader. Whether a real model follows is the eval's to say.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from langchain_core.messages import AIMessage, BaseMessage, ToolMessage

from concierge.config import ModelTier
from concierge.evals.run import main


def _call(name: str, args: dict[str, Any], call_id: str) -> dict[str, Any]:
    return {"name": name, "args": args, "id": call_id, "type": "tool_call"}


def _outcome(record_dir: Path) -> dict[str, Any]:
    (path,) = record_dir.glob("*.json")
    loaded: dict[str, Any] = json.loads(path.read_text(encoding="utf-8"))
    outcome: dict[str, Any] = loaded["scenario_outcomes"][0]
    return outcome


def _last_result(messages: list[BaseMessage], name: str) -> str:
    result = messages[-1]
    assert isinstance(result, ToolMessage) and result.name == name, result
    return str(result.text)


class _Model:
    """Plays ``steps`` in order; each is an answer, or a check of the messages that returns one."""

    def __init__(self, steps: list[Any]) -> None:
        self.steps = list(steps)
        self.calls = 0

    async def ainvoke(self, messages: list[BaseMessage], config: Any = None, **_: Any) -> Any:
        self.calls += 1
        step = self.steps.pop(0) if self.steps else AIMessage(content="Anything else?")
        return step(messages) if callable(step) else step


# --- RE-12 --------------------------------------------------------------------------------------

USUAL_OFFER = "Your usual Men's Haircut with Marcus at Sharp and Co. Barbers, and when?"


def test_re12_no_service_named_puts_the_usual_to_them_not_what_service(tmp_path: Path) -> None:
    seen: dict[str, str] = {}

    def relays_the_question(messages: list[BaseMessage]) -> AIMessage:
        seen["result"] = _last_result(messages, "find_openings")
        return AIMessage(content=USUAL_OFFER)

    model = _Model(
        [
            AIMessage(content="", tool_calls=[_call("find_openings", {"near_me": True}, "c1")]),
            relays_the_question,
        ]
    )
    code = main(
        [
            *("-k", "1", "--golden", "v3", "--scenario", "RE-12", "--trace"),
            *("--with", "spoken,preferences,memory"),
        ],
        model_factory=lambda tier, tools: model,
        record_dir=tmp_path,
    )
    result = seen["result"]
    assert result.startswith("Not searched: ask first."), result
    assert f'"{USUAL_OFFER}"' in result, result
    assert "What service" not in result
    assert "search_providers" in result and "get_availability" in result
    outcome = _outcome(tmp_path)
    (rep,) = outcome["traces"]["repetitions"]
    assert rep["turns"][0]["reply"] == USUAL_OFFER
    assert code == 0, outcome["golden"][0]["checks"]


def test_re12_without_the_card_the_question_is_unchanged(tmp_path: Path) -> None:
    """The usual comes only from the memory card (consent and ``caller_memory_enabled``): with
    the card off, the ask-first question is the one it always was."""
    seen: dict[str, str] = {}

    def relays(messages: list[BaseMessage]) -> AIMessage:
        seen["result"] = _last_result(messages, "find_openings")
        return AIMessage(content="What service, and when?")

    model = _Model(
        [
            AIMessage(content="", tool_calls=[_call("find_openings", {"near_me": True}, "c1")]),
            relays,
        ]
    )
    main(
        ["-k", "1", "--golden", "v3", "--scenario", "RE-12", "--with", "spoken"],
        model_factory=lambda tier, tools: model,
        record_dir=tmp_path,
    )
    assert '"What service, and when?"' in seen["result"], seen["result"]
    assert "usual" not in seen["result"]


# --- BK-17 --------------------------------------------------------------------------------------

AVAILABILITY = {
    "business_id": "biz_salon_1",
    "location_id": "loc_bne_valley",
    "service": "Men's Haircut",
    "staff_name": "Marcus",
}


def test_bk17_this_friday_on_a_friday_is_today_then_next_friday_is_the_24th(
    tmp_path: Path,
) -> None:
    seen: dict[str, Any] = {}

    def reads_the_date(messages: list[BaseMessage]) -> AIMessage:
        today = json.loads(_last_result(messages, "current_date"))
        seen["today"] = today
        assert today["weekday"] == "Friday" and today["date"] == "2026-07-17"
        friday = today["this_weekday"]["Friday"]
        return AIMessage(
            content="",
            tool_calls=[
                _call(
                    "get_availability",
                    {**AVAILABILITY, "date_from": friday, "date_to": friday},
                    "c_today",
                )
            ],
        )

    def says_today_and_asks_once(messages: list[BaseMessage]) -> AIMessage:
        seen["today_slots"] = _last_result(messages, "get_availability")
        return AIMessage(
            content="Marcus has nothing left today, Friday the 17th. Or did you mean next Friday?"
        )

    def next_friday(messages: list[BaseMessage]) -> AIMessage:
        week_out = seen["today"]["weekday_dates"]["Friday"]
        return AIMessage(
            content="",
            tool_calls=[
                _call(
                    "get_availability",
                    {**AVAILABILITY, "date_from": week_out, "date_to": week_out},
                    "c_next",
                )
            ],
        )

    def offers(messages: list[BaseMessage]) -> AIMessage:
        seen["next_slots"] = _last_result(messages, "get_availability")
        return AIMessage(content="Next Friday the 24th, Marcus has 11, quarter to 12 or 12:30.")

    model = _Model(
        [
            AIMessage(content="", tool_calls=[_call("current_date", {}, "c_date")]),
            reads_the_date,
            says_today_and_asks_once,
            next_friday,
            offers,
        ]
    )
    code = main(
        [
            *("-k", "1", "--golden", "v3", "--scenario", "BK-17", "--trace"),
            *("--with", "spoken,preferences,memory,tools"),
        ],
        model_factory=lambda tier, tools: model,
        record_dir=tmp_path,
    )
    assert seen["today"]["this_weekday"] == {"Friday": "2026-07-17"}
    assert seen["today"]["weekday_dates"]["Friday"] == "2026-07-24"  # a bare "Friday" is unchanged
    assert "2026-07-24T11:45" in seen["next_slots"]
    outcome = _outcome(tmp_path)
    checks = {c["id"]: c["pass"] for c in outcome["golden"][0]["checks"]}
    assert checks["Q02"] is True  # one question
    assert code == 0, outcome["golden"][0]["checks"]


def test_bk17_the_date_tool_texts_say_this_friday_on_a_friday_is_today() -> None:
    from concierge.brain.prompt_rules import rule_by_id
    from concierge.tools import build_tools
    from concierge.tools.backend import StubBackend
    from concierge.tools.compact_schemas import COMPACT_DESCRIPTIONS

    tool = {t.name: t.description for t in build_tools(StubBackend())}["current_date"]
    for text in (tool, COMPACT_DESCRIPTIONS["current_date"]):
        assert "this_weekday" in text and "Or did you mean next Friday?" in text
    rule = rule_by_id("grounding.resolve-dates-with-current-date").text
    assert "`this_weekday`" in rule and "a week from today" in rule


# --- CQ-01 --------------------------------------------------------------------------------------

LUNCH = {"from_time": "11:00", "to_time": "14:00"}


def test_cq01_around_lunch_is_eleven_to_two_and_finds_both_reference_times(
    tmp_path: Path,
) -> None:
    seen: dict[str, Any] = {}

    def checks_the_usual_venue(messages: list[BaseMessage]) -> AIMessage:
        # The handles the search gave, as a real model passes them on (the guards key on them).
        found = json.loads(_last_result(messages, "search_providers"))
        rows = found["providers"] if isinstance(found, dict) else found
        venue = {"business_id": rows[0]["business_id"], "location_id": rows[0]["location_id"]}
        seen["venue"] = venue
        args = {**AVAILABILITY, **venue, "date_from": "2026-07-24", "date_to": "2026-07-24"}
        return AIMessage(
            content="", tool_calls=[_call("get_availability", args | LUNCH, "c_slots")]
        )

    def offers_two(messages: list[BaseMessage]) -> AIMessage:
        seen["slots"] = _last_result(messages, "get_availability")
        return AIMessage(
            content="Your usual Men's Haircut with Marcus at Sharp and Co. Barbers? Friday the "
            "24th he has quarter to twelve or half past twelve."
        )

    def holds_the_pick(messages: list[BaseMessage]) -> AIMessage:
        slots = json.loads(seen["slots"])["days"][0]["slots"]
        slot = next(
            s
            for s in slots
            if s["start_at"].startswith("2026-07-24T12:30") and s["staff_name"] == "Marcus"
        )
        args = {
            **AVAILABILITY,
            **seen["venue"],
            "staff_id": slot["staff_id"],
            "start_at": slot["start_at"],
        }
        return AIMessage(content="", tool_calls=[_call("hold_create_booking", args, "c_hold")])

    model = _Model(
        [
            AIMessage(
                content="",
                tool_calls=[
                    _call("search_providers", {"query": "Sharp and Co. Barbers"}, "c_find")
                ],
            ),
            checks_the_usual_venue,
            offers_two,
            holds_the_pick,
            AIMessage(content="Done, booked with Marcus, Friday 24 July at 12:30."),
        ]
    )

    def factory(tier: ModelTier, tools: list[Any]) -> _Model:
        texts = {t.name: t.description for t in tools}
        seen["texts"] = texts
        return model

    code = main(
        [
            *("-k", "1", "--golden", "v3", "--scenario", "CQ-01", "--trace"),
            *("--with", "spoken,preferences,memory,tools"),
        ],
        model_factory=factory,
        record_dir=tmp_path,
    )
    # The bound (compact) texts say what lunch is, on every tool a lunch request can reach.
    for name in ("get_availability", "search_providers", "find_openings"):
        assert "lunch" in seen["texts"][name] and "11:00-14:00" in seen["texts"][name], name
    # That window holds both of the reference's times; 11:30 to 12:30 held one.
    assert "2026-07-24T11:45" in seen["slots"] and "2026-07-24T12:30" in seen["slots"]
    outcome = _outcome(tmp_path)
    checks = {c["id"]: c["pass"] for c in outcome["golden"][0]["checks"]}
    assert checks["B03.1"] is True  # one booking Fri 24 Jul 12:30 Marcus
    assert code == 0, outcome["golden"][0]["checks"]


def test_cq01_the_long_tool_texts_say_lunch_too() -> None:
    from concierge.tools import build_tools
    from concierge.tools.backend import StubBackend

    texts = {t.name: t.description for t in build_tools(StubBackend())}
    for name in ("get_availability", "search_providers", "find_openings"):
        assert "lunch" in texts[name] and "11:00" in texts[name] and "14:00" in texts[name], name
