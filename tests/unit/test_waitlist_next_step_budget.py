"""The waitlist next-step line has room left for it (golden WL-04, code record ``457e1efbb7b1``).

WL-04 rep 0 went out at 32 words: the join report "You're on the waitlist for a Men's Haircut at
Sharp and Co. Barbers, Saturday between ten in the morning and two in the afternoon." (24) passed
the spoken length net, and the next-step line (8) was added after it. Now the net and the shorten
pass run with the next step's words reserved, so the report is cut to fit before the line is added.
"""

from __future__ import annotations

from collections.abc import Iterator
from typing import Any

import pytest
from langchain_core.messages import AIMessage, SystemMessage

from concierge.brain.graph import WAITLIST_NEXT_STEP
from concierge.brain.spoken import SHORTEN_NOTE, shorter_reply_kept
from concierge.config import get_settings

from .test_waitlist_next_step import _join, _Script

WL04_REPORT = (
    "You're on the waitlist for a Men's Haircut at Sharp and Co. Barbers, Saturday between ten in "
    "the morning and two in the afternoon."
)
WL04_SHORT = (
    "You're on the waitlist for a Men's Haircut at Sharp and Co. Barbers, Saturday between ten "
    "and two."
)
NAMES = frozenset({"Men", "Haircut", "Sharp", "Co", "Barbers"})


@pytest.fixture
def flags(monkeypatch: pytest.MonkeyPatch) -> Iterator[pytest.MonkeyPatch]:
    get_settings.cache_clear()
    yield monkeypatch
    get_settings.cache_clear()


class _Shortening(_Script):
    """``_Script``, and the shorten pass's rewrite: ``rewrite``. Records each note it was given."""

    def __init__(self, reply: str, rewrite: str) -> None:
        super().__init__(reply)
        self.rewrite = rewrite
        self.notes: list[str] = []

    def factory(self, tier: Any, tools: Any) -> Any:
        inner = super().factory(tier, tools)
        outer = self

        class _Model:
            async def ainvoke(self, messages: Any, config: Any = None, **_: Any) -> AIMessage:
                first = messages[0]
                if isinstance(first, SystemMessage) and str(first.content).startswith(SHORTEN_NOTE):
                    outer.calls += 1
                    outer.notes.append(str(first.content))
                    return AIMessage(content=outer.rewrite)
                return await inner.ainvoke(messages, config)

        return _Model()


def test_the_wl04_rewrite_keeps_what_was_done_and_the_window() -> None:
    assert shorter_reply_kept(WL04_REPORT, WL04_SHORT, NAMES, wrote=True)


async def test_wl04_the_report_is_cut_to_leave_room_for_the_next_step(
    flags: pytest.MonkeyPatch, monkeypatch: pytest.MonkeyPatch
) -> None:
    flags.setenv("CONCIERGE_SPOKEN_REPLIES_ENABLED", "true")
    script = _Shortening(WL04_REPORT, WL04_SHORT)
    from . import test_waitlist_next_step as base

    monkeypatch.setattr(base, "_Script", lambda reply: script)
    said, _ = await _join(WL04_REPORT, "wl04-budget")

    assert said == f"{WL04_SHORT} {WAITLIST_NEXT_STEP}"
    assert len(said.split()) <= 30
    assert len(WL04_REPORT.split()) + len(WAITLIST_NEXT_STEP.split()) > 30, "the 32-word reply"
    # search, join, the report, and its one rewrite
    assert script.calls == 4
    (note,) = script.notes
    budget = 30 - len(WAITLIST_NEXT_STEP.split())
    assert f"{budget} words" in note, "the note says the room the reply has"


async def test_a_report_that_fits_with_the_next_step_gets_no_rewrite(
    flags: pytest.MonkeyPatch, monkeypatch: pytest.MonkeyPatch
) -> None:
    flags.setenv("CONCIERGE_SPOKEN_REPLIES_ENABLED", "true")
    script = _Shortening(WL04_SHORT, "unused")
    from . import test_waitlist_next_step as base

    monkeypatch.setattr(base, "_Script", lambda reply: script)
    said, _ = await _join(WL04_SHORT, "wl04-fits")
    assert said == f"{WL04_SHORT} {WAITLIST_NEXT_STEP}"
    assert script.calls == 3 and script.notes == []


async def test_wl04_over_limit_rewrite_is_not_kept(
    flags: pytest.MonkeyPatch, monkeypatch: pytest.MonkeyPatch
) -> None:
    """FX-30: a rewrite shorter than the draft but still over the budget is refused, not kept."""
    flags.setenv("CONCIERGE_SPOKEN_REPLIES_ENABLED", "true")
    draft = WL04_REPORT.replace("You're", "You are", 1)  # 25w (+ 8w next step = 33w)
    over_budget = WL04_REPORT  # 24w: shorter than draft, but 24 + 8 = 32w > 30
    assert len(over_budget.split()) < len(draft.split())
    assert len(over_budget.split()) + len(WAITLIST_NEXT_STEP.split()) > 30
    script = _Shortening(draft, over_budget)
    from . import test_waitlist_next_step as base

    monkeypatch.setattr(base, "_Script", lambda reply: script)
    said, _ = await _join(draft, "wl04-over-budget")
    assert said == f"{draft} {WAITLIST_NEXT_STEP}"
    assert script.calls == 5, "first over-limit rewrite refused, retried once, also refused"
    assert "it was over 22 words" in script.notes[1]


def test_fx30_waitlist_committed_content_uses_short_readback_window() -> None:
    """FX-30: ``_committed_content`` for ``join_waitlist`` uses the readback's short window."""
    from concierge.brain.graph import _committed_content

    base = {
        "service": "Men's Haircut",
        "business_name": "Sharp and Co. Barbers",
        "timezone": "Australia/Brisbane",
    }
    wl04 = _committed_content(
        "join_waitlist",
        {
            **base,
            "preferred_from": "2026-07-18T10:00:00+10:00",
            "preferred_until": "2026-07-18T14:00:00+10:00",
        },
    )
    assert "on Saturday the eighteenth between ten and two." in wl04, wl04
    assert "in the morning" not in wl04 and "in the afternoon" not in wl04, wl04

    wl07 = _committed_content(
        "join_waitlist",
        {
            **base,
            "preferred_from": "2026-07-18T14:00:00+10:00",
            "preferred_until": "2026-07-18T23:59:00+10:00",
        },
    )
    assert "on Saturday the eighteenth after two." in wl07, wl07

    wl01 = _committed_content(
        "join_waitlist",
        {
            **base,
            "preferred_from": "2026-07-18T00:00:00+10:00",
            "preferred_until": "2026-07-18T23:59:00+10:00",
        },
    )
    assert "on Saturday the eighteenth, any time." in wl01, wl01

    wl02 = _committed_content(
        "join_waitlist",
        {
            **base,
            "preferred_from": "2026-07-18T09:00:00+10:00",
            "preferred_until": "2026-07-18T18:00:00+10:00",
        },
    )
    assert "on Saturday the eighteenth between nine and six in the evening." in wl02, wl02
    assert "in the morning" not in wl02, wl02
