"""A waitlist join tells the caller what happens next (golden W01, judged record of 2026-12-11).

The judge failed WL-01, WL-02, WL-09 and WL-11 0/4: after a join the reply named the service, the
venue and the window but never what happens next. The commit note asked only for those three, so
"I'll let you know if a spot opens" came by chance (about 1 in 3). Now:

- after a ``join_waitlist`` commit, a reply with no next-step sentence gets a fixed one, in code;
- the length net never drops a next-step sentence;
- the "already on that waitlist" refusal carries the next step, its grader phrase unchanged;
- the no-priority rule ends on a question offering the normal waitlist (WL-11).

What happens next is Go's own (waitlist rev 5, FR-033): a freed time is held and offered to the
first fitting entry, who is told in their feed and by push. So the words are "You'll get a
notification", never "I'll let you know": the concierge does not do the telling.
"""

from __future__ import annotations

import json
from collections.abc import Iterator
from typing import Any

import pytest
from langchain_core.messages import AIMessage, HumanMessage, ToolMessage
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.types import Command

from concierge.brain.graph import WAITLIST_NEXT_STEP, build_graph
from concierge.brain.prompt_rules import rule_by_id
from concierge.brain.spoken import trim_spoken
from concierge.config import get_settings
from concierge.evals.grading.code import _ALREADY_WAITING_RE
from concierge.tools.backend import StubBackend
from concierge.tools.principal import PRINCIPAL_CONFIG_KEY, Principal
from concierge.tools.refusals import refusal

USER = Principal(user_id="u1")

# WL-01 rep 0 of the judged record (…221239…): the reply after the join, word for word.
WL01_REPLY = (
    "You're on the waitlist for a Men's Haircut at Sharp and Co. Barbers for Saturday the "
    "eighteenth, any time that frees up."
)
# WL-02 rep 0 of the same record.
WL02_REPLY = (
    "You're on the waitlist for a men's haircut at Sharp and Co. Barbers this Saturday, all day. "
    "The details are in your app."
)


@pytest.fixture
def flags(monkeypatch: pytest.MonkeyPatch) -> Iterator[pytest.MonkeyPatch]:
    get_settings.cache_clear()
    yield monkeypatch
    get_settings.cache_clear()


def _call(name: str, args: dict[str, Any], call_id: str) -> dict[str, Any]:
    return {"name": name, "args": args, "id": call_id, "type": "tool_call"}


class _Script:
    """Search, then join the waitlist for what the search found, then ``reply`` after the commit.
    Every model call is counted."""

    def __init__(self, reply: str) -> None:
        self.reply = reply
        self.calls = 0

    def factory(self, tier: Any, tools: Any) -> Any:
        outer = self

        class _Model:
            async def ainvoke(self, messages: Any, config: Any = None, **_: Any) -> AIMessage:
                outer.calls += 1
                last = messages[-1]
                if isinstance(last, ToolMessage) and last.name == "confirm_hold":
                    return AIMessage(content=outer.reply)
                if isinstance(last, ToolMessage) and last.name == "search_providers":
                    found = json.loads(str(last.content))[0]
                    return AIMessage(
                        content="",
                        tool_calls=[
                            _call(
                                "hold_join_waitlist",
                                {
                                    "business_id": found["business_id"],
                                    "location_id": found["location_id"],
                                    "service": "Men's Haircut",
                                    "preferred_from": "2026-07-18T00:00:00+10:00",
                                    "preferred_until": "2026-07-18T23:59:00+10:00",
                                },
                                "c_join",
                            )
                        ],
                    )
                return AIMessage(
                    content="",
                    tool_calls=[
                        _call(
                            "search_providers",
                            {"query": "Sharp", "area": "Fortitude Valley"},
                            "c_search",
                        )
                    ],
                )

        return _Model()


async def _join(reply: str, thread: str) -> tuple[str, _Script]:
    script = _Script(reply)
    graph = build_graph(StubBackend(), checkpointer=InMemorySaver(), model_factory=script.factory)
    config: dict[str, Any] = {"configurable": {PRINCIPAL_CONFIG_KEY: USER, "thread_id": thread}}
    first = await graph.ainvoke(
        {
            "messages": [
                HumanMessage(
                    content="Put me on the waitlist for a men's haircut at Sharp & Co Barbers in "
                    "Fortitude Valley for Saturday 18 July, any time that frees up"
                )
            ]
        },
        config=config,
    )
    assert "__interrupt__" in first, "the join was not proposed"
    done = await graph.ainvoke(Command(resume={"confirmed": True}), config=config)
    return str(done["messages"][-1].content), script


def test_the_next_step_is_a_notification_not_a_promise_the_concierge_keeps() -> None:
    assert WAITLIST_NEXT_STEP == "You'll get a notification if a spot opens."


@pytest.mark.parametrize("spoken", [False, True])
async def test_after_a_join_a_reply_without_the_next_step_gets_it(
    flags: pytest.MonkeyPatch, spoken: bool
) -> None:
    flags.setenv("CONCIERGE_SPOKEN_REPLIES_ENABLED", str(spoken).lower())
    said, script = await _join(WL01_REPLY, f"wl-next-{spoken}")
    assert said == f"{WL01_REPLY} {WAITLIST_NEXT_STEP}"
    # search, join, the reply: nothing added a model call.
    assert script.calls == 3


async def test_after_a_join_the_next_step_comes_before_nothing_else(
    flags: pytest.MonkeyPatch,
) -> None:
    said, _ = await _join(WL02_REPLY, "wl-next-02")
    assert said == f"{WL02_REPLY} {WAITLIST_NEXT_STEP}"


@pytest.mark.parametrize(
    "reply",
    [
        "You're on the waitlist for Saturday at Sharp and Co. I'll let you know if a spot opens.",
        "Done, you're on the waitlist. You'll get a notification if a time frees up.",
        "You're on the Saturday waitlist; we'll message you when a slot comes up.",
    ],
)
async def test_a_reply_that_already_says_what_happens_next_is_left_alone(
    flags: pytest.MonkeyPatch, reply: str
) -> None:
    said, _ = await _join(reply, f"wl-has-{hash(reply)}")
    assert said == reply


def test_the_commit_note_asks_for_the_next_step() -> None:
    from concierge.brain.graph import _committed_content

    note = _committed_content(
        "join_waitlist",
        {
            "service": "Men's Haircut",
            "business_name": "Sharp and Co. Barbers",
            "timezone": "Australia/Brisbane",
            "preferred_from": "2026-07-18T00:00:00+10:00",
            "preferred_until": "2026-07-18T23:59:00+10:00",
        },
    )
    assert WAITLIST_NEXT_STEP in note


def test_the_length_net_never_drops_the_next_step() -> None:
    """A 34-word join report: the next step is a sentence with no fact in it, the kind the net
    drops first, unless a write was reported this turn."""
    long = (
        "You're on the waitlist for a Men's Haircut at Sharp and Co. Barbers on Saturday the "
        "eighteenth, any time. You'll get a notification if a spot opens. Anything else?"
    )
    kept = trim_spoken(long, limit=20, names=frozenset({"Sharp", "Barbers", "Haircut"}), wrote=True)
    assert WAITLIST_NEXT_STEP in kept


def test_already_waiting_carries_the_next_step_and_the_grader_phrase() -> None:
    said = str(refusal("already_waiting"))
    assert _ALREADY_WAITING_RE.search(said), "code.py's G-D21 match must still find it"
    assert "nothing was added" in said
    assert "notification if a spot opens" in said


def test_the_no_priority_rule_offers_the_waitlist_and_says_what_happens_next() -> None:
    """FX-12 (WL-11): "…add you to the waitlist. Want that?" failed W01 for giving no next step;
    the rule now says what the waitlist does instead of asking."""
    text = rule_by_id("conduct.no-waitlist-priority").text
    assert "add you to the waitlist" in text
    assert "you'll hear as soon as a time frees" in text
    assert 'Want that?"' not in text


def test_the_api_sends_the_words_with_the_next_step_in_place_of_the_streamed_ones() -> None:
    from concierge.api import _options_instead_words
    from concierge.brain.graph import NEXT_STEP_MARK

    told = AIMessage(
        content=f"{WL01_REPLY} {WAITLIST_NEXT_STEP}", additional_kwargs={NEXT_STEP_MARK: True}
    )
    assert _options_instead_words({"agent": {"messages": [told]}}) == told.content
