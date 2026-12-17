"""Fix round 9, turn order and flow (golden v3 Q03, Q04, Q05): BK-04, CL-01, BK-03, RE-07.

Each case failed in both baseline runs, and passed or failed by how the model happened to phrase a
reply. The causes, and what is now in code:

- BK-04 (Q03, at most three clock times in one reply). After the commit was refused as taken, the
  model re-read the day and offered three times beside the one taken: "Sorry, Monday at 3pm was
  just taken. … Monday at 4pm, 5pm or 11am?" is four. It passed only when it chose to say two, or
  said them in words. The brain's own line (``options_instead``) now replaces a reply that names
  more than two free times beside the taken one, and itself names two.
- CL-01 (Q03). ``check_schedule_conflicts`` handed the model Go's "Dentist, 15:00–16:00" and told it
  to say the clash "including its time": "overlaps your dentist from 3 to 4pm … 3pm anyway, 4:30pm
  or 1pm?" is four. When the model went straight to the hold instead, the gate's line named the
  event at its start only, and the case passed. Both paths now carry the same line (``say``).
- BK-03 (Q04, no list read aloud). ``find_openings``'s say line joined each venue's time and price
  with a comma ("Sharp and Co. Barbers at eleven in the morning, sixty-five Australian dollars,
  QuickClips Express …"): five commas, allowed only while every price kept its currency. A reply
  that said "at 11am, 65," read as a list. The line now says "at eleven for sixty-five dollars",
  and the spoken pass joins "11am, 65" the same way in a reply that would read as a list.
- RE-07 (Q05, spoken form). A reply in Russian said "в 15:00": a 24-hour time. It passed when the
  times it picked were before one. The spoken pass now says 13:00 to 23:59 on a 12-hour clock,
  in Russian as Russian says it ("в 3 дня").
"""

from __future__ import annotations

import json
from collections.abc import Iterator
from datetime import UTC, datetime, timedelta
from typing import Any
from zoneinfo import ZoneInfo

import pytest
from langchain_core.messages import AIMessage, HumanMessage, ToolMessage
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.types import Command

from concierge.brain.caller_pick import OPTIONS_INSTEAD_MARK
from concierge.brain.graph import build_graph
from concierge.brain.spoken import spoken_reply
from concierge.config import get_settings
from concierge.evals.grading.code import banned_forms, is_list, options_in
from concierge.evals.grading.fixture_v3 import backend_for
from concierge.tools import build_tools
from concierge.tools.backend import StubBackend
from concierge.tools.capabilities import CLASH_NOT_HELD_PREFIX
from concierge.tools.contracts import BookingStatus, DataConsentKind
from concierge.tools.handles import InMemoryHandleStore
from concierge.tools.principal import PRINCIPAL_CONFIG_KEY, Principal

from ._caller_picked import caller_picked
from .test_ask_first_booking import (
    ASKED,
    BLADE,
    KWIK,
    OpeningsBackend,
    _find,
    _price,
    _result,
    _turn,
    _venue,
    at,
)
from .test_caller_pick_fx24 import AEST, MONDAY, _call_msg, _FX24Backend

BRISBANE = ZoneInfo("Australia/Brisbane")
NOW = datetime(2026, 7, 17, 0, 0, tzinfo=UTC)  # Friday 10:00 in Brisbane
USER = Principal(user_id="u1")


@pytest.fixture
def spoken(monkeypatch: pytest.MonkeyPatch) -> Iterator[pytest.MonkeyPatch]:
    """The eval's ``--with spoken``: the spoken pass runs on every final reply."""
    get_settings.cache_clear()
    monkeypatch.setenv("CONCIERGE_SPOKEN_REPLIES_ENABLED", "true")
    yield monkeypatch
    get_settings.cache_clear()


def _config(thread: str) -> dict[str, Any]:
    return {"configurable": {PRINCIPAL_CONFIG_KEY: USER, "thread_id": thread}}


class _Scripted:
    """Plays its replies in order and counts the calls."""

    def __init__(self, replies: list[AIMessage]) -> None:
        self._replies = list(replies)
        self.calls = 0

    async def ainvoke(self, messages: Any, config: Any = None, **_: Any) -> AIMessage:
        self.calls += 1
        return self._replies.pop(0) if self._replies else AIMessage(content="Anything else?")


# --- BK-04: after "just taken", two other times ------------------------------------------------

_MONDAY_READ = {
    "business_id": "biz_salon_1",
    "location_id": "loc_bne_valley",
    "service": "Men's Haircut",
    "staff_name": "Marcus",
    "date_from": "2026-07-20T00:00:00+10:00",
    "date_to": "2026-07-20T23:59:00+10:00",
}


def _bk04_world() -> _FX24Backend:
    """Mon 20 Jul 15:00 with Marcus is taken by another client at the commit; after it, Marcus is
    free at 9, 11, 14 and 16 (``_FX24Backend``)."""
    backend = _FX24Backend(now=datetime(2026, 7, 17, 10, 0, tzinfo=AEST))
    backend.set_data_consent(DataConsentKind.PREVIOUS_BOOKINGS, True)
    backend.seed_booking(
        owner="caller",
        business_id="biz_salon_1",
        location_id="loc_bne_valley",
        service="Men's Haircut",
        staff_name="Marcus",
        start_at=datetime(2026, 6, 19, 15, 0, tzinfo=AEST),
        status=BookingStatus.COMPLETED,
        user_id="u1",
    )
    backend.seed_booking(
        owner="other",
        business_id="biz_salon_1",
        location_id="loc_bne_valley",
        service="Men's Haircut",
        staff_name="Marcus",
        start_at=MONDAY.replace(hour=15),
        appears="at_commit",
    )
    return backend


async def _bk04_to_the_taken_commit(draft: str) -> tuple[Any, _Scripted]:
    """BK-04 turns 1-3 through the graph: the usual confirmed, the hold, then the Confirm tap whose
    commit is refused as taken; the model re-reads Monday and drafts ``draft``."""
    backend = _bk04_world()
    model = _Scripted(
        [
            _call_msg("c_av_1", "get_availability", _MONDAY_READ),
            AIMessage(
                content="Your usual Men's Haircut with Marcus at Sharp and Co., Monday at 3?"
            ),
            _call_msg(
                "c_hold",
                "hold_create_booking",
                {
                    "business_id": "biz_salon_1",
                    "location_id": "loc_bne_valley",
                    "service": "Men's Haircut",
                    "staff_name": "Marcus",
                    "start_at": MONDAY.replace(hour=15).isoformat(),
                },
            ),
            _call_msg("c_av_2", "get_availability", _MONDAY_READ),
            AIMessage(content=draft),
        ]
    )
    graph = build_graph(backend, checkpointer=InMemorySaver(), model_factory=lambda t, x: model)
    config = _config("u1:r9-bk04")
    first = await graph.ainvoke(
        {
            "messages": [HumanMessage(content="Book the usual Monday 3pm.")],
            "pending_confirmation": None,
        },
        config=config,
    )
    assert "__interrupt__" not in first, "turn 1 confirms the usual and holds nothing"
    held = await graph.ainvoke({"messages": [HumanMessage(content="Yes.")]}, config=config)
    assert "__interrupt__" in held, "the yes to the usual holds and reads back"
    taken = await graph.ainvoke(Command(resume={"confirmed": True}), config=config)
    assert "__interrupt__" not in taken
    assert await backend.my_bookings(USER) == [], "nothing was booked at the taken time"
    return taken, model


# The model's own words in the baseline's three runs, with the times the stub has free after it.
BK04_THREE_OTHERS = "Sorry, Monday at 3pm was just taken. Marcus's closest times are on screen. Monday at 4pm, 2pm or 11am?"  # noqa: E501
BK04_LINE = (
    "Sorry, three in the afternoon was just taken. Which time suits you: Monday at two or four?"  # noqa: E501
)


async def test_bk04_a_reply_offering_three_others_beside_the_taken_time_is_replaced() -> None:
    assert options_in(BK04_THREE_OTHERS) == 4, "the baseline's shape: four clock times"

    taken, model = await _bk04_to_the_taken_commit(BK04_THREE_OTHERS)

    final = taken["messages"][-1]
    assert isinstance(final, AIMessage)
    assert final.additional_kwargs[OPTIONS_INSTEAD_MARK]["tool"] == "get_availability"
    assert final.content == BK04_LINE
    assert model.calls == 5, "usual read, usual reply, hold, re-read, the reply; no second draft"


async def test_bk04_a_reply_offering_two_others_goes_out_as_the_model_said_it() -> None:
    draft = "Sorry, Monday at 3pm was just taken. Marcus has Monday at 2pm or 4pm. Which suits?"
    assert options_in(draft) == 3

    taken, _model = await _bk04_to_the_taken_commit(draft)

    final = taken["messages"][-1]
    assert OPTIONS_INSTEAD_MARK not in final.additional_kwargs
    assert final.content == draft


# --- CL-01: one clash line whichever tool found it ---------------------------------------------

QUICKCLIPS = {
    "business_id": "biz_salon_2",
    "service": "Men's Haircut",
    "start_at": datetime(2026, 7, 20, 15, 0, tzinfo=BRISBANE).isoformat(),
    "location_id": "loc_bne_westend",
}
CL01_LINE = "That overlaps your Dentist at three. Still book three, or half past four or one?"


def _cl01_world() -> StubBackend:
    """CL-01's own world (the golden v3 fixture the eval runs it in, where QuickClips is free on
    Monday at 13:00 and 16:30), with its 'Dentist' Mon 20 Jul 15:00-16:00 and calendar consent."""
    backend = backend_for("v3", "CL-01")
    assert backend is not None
    backend.set_data_consent(DataConsentKind.CALENDAR, True)
    start = datetime(2026, 7, 20, 15, 0, tzinfo=BRISBANE)
    backend.seed_calendar_item(title="Dentist", start_at=start, end_at=start + timedelta(hours=1))
    return backend


async def test_cl01_check_schedule_conflicts_says_the_clash_as_the_released_hold_does() -> None:
    tools = {t.name: t for t in build_tools(_cl01_world(), handle_store=InMemoryHandleStore())}
    message = await tools["check_schedule_conflicts"].ainvoke(
        {"name": "check_schedule_conflicts", "args": QUICKCLIPS, "id": "c1", "type": "tool_call"},
        _config("u1:r9-cl01-check"),
    )
    verdict = json.loads(str(message.content))

    assert verdict["say"] == CL01_LINE
    # The event's start, the time asked and the two free times: three times, never its end.
    assert not any(word in verdict["say"] for word in (" to four", "until", "ends", "–"))
    assert "including its time" not in verdict["next_step"]
    assert "`say`" in verdict["next_step"] and "not when the event ends" in verdict["next_step"]


async def test_cl01_the_hold_path_gives_the_same_line() -> None:
    """Through the graph: the model holds 3pm at once; the gate releases it over the unheard clash
    and its answer carries the very line ``check_schedule_conflicts`` gives."""
    backend = _cl01_world()
    model = _Scripted(
        [
            _call_msg("c_hold", "hold_create_booking", QUICKCLIPS),
            AIMessage(content=CL01_LINE),
        ]
    )
    graph = build_graph(backend, checkpointer=InMemorySaver(), model_factory=lambda t, x: model)
    result = await graph.ainvoke(
        {
            "messages": [
                *caller_picked({"name": "hold_create_booking", "args": QUICKCLIPS}),
                HumanMessage(
                    content="Book a men's haircut at QuickClips Express this Monday at 3pm"
                ),
            ],
            "pending_confirmation": None,
        },
        config=_config("u1:r9-cl01-hold"),
    )

    assert "__interrupt__" not in result, "no readback over a clash the caller has not heard"
    answer = next(
        m for m in result["messages"] if isinstance(m, ToolMessage) and m.tool_call_id == "c_hold"
    )
    assert str(answer.content).startswith(CLASH_NOT_HELD_PREFIX)
    assert f'like: "{CL01_LINE}"' in str(answer.content)
    assert await backend.my_bookings(USER) == []
    assert model.calls == 2


# --- BK-03: priced choices that are not a list -------------------------------------------------

NEWSTEAD = _venue("Newstead Barber Lounge", 2.5, ["Men's Haircut"])


def _three_venues() -> OpeningsBackend:
    return OpeningsBackend(
        [
            (BLADE, [_price("Classic Cut", 65)], {"Classic Cut": [at(11, 45)]}),
            (KWIK, [_price("Kwik Cut", 35)], {"Kwik Cut": [at(11)]}),
            (NEWSTEAD, [_price("Men's Haircut", 55)], {"Men's Haircut": [at(12)]}),
        ]
    )


async def test_bk03_the_say_line_joins_each_time_to_its_price_without_a_comma() -> None:
    result, _ = await _turn(_three_venues(), [HumanMessage(content=ASKED)], [_find()])

    say = _result(result)["say"]
    assert "at eleven in the morning for thirty-five Australian dollars" in say, say
    assert "at midday for fifty-five Australian dollars" in say, say
    assert say.count(",") <= 2, say
    assert not is_list(say, choices=True)


@pytest.mark.parametrize(
    "draft",
    [
        # The rerun's three replies, word for word: each was a Q04 failure.
        "Friday the 24th offers Sharp and Co. Barbers (11am, 65), Newstead Barber Lounge (midday, "
        "55), or QuickClips Express (11am, 35). Prices are in Australian dollars. Which one?",
        "Friday’s options are on screen. Sharp and Co. Barbers at 11am, 65, QuickClips Express at "
        "11am, 35, or Newstead Barber Lounge at noon, 55 Australian dollars. Which one?",
        "Friday’s options are on screen. Sharp and Co. Barbers 11am, 65 Australian dollars, "
        "Newstead Barber Lounge midday, 55, or QuickClips Express 11am, 35. Which one?",
    ],
)
async def test_bk03_a_reply_of_priced_choices_is_not_read_as_a_list(
    spoken: pytest.MonkeyPatch, draft: str
) -> None:
    assert is_list(draft, choices=True), "the baseline failed Q04"
    model = _Scripted([AIMessage(content=draft)])
    graph = build_graph(
        StubBackend(now=NOW), checkpointer=InMemorySaver(), model_factory=lambda t, x: model
    )
    result = await graph.ainvoke(
        {
            "messages": [HumanMessage(content="What are the options and the prices?")],
            "pending_confirmation": None,
        },
        config=_config("u1:r9-bk03"),
    )

    said = str(result["messages"][-1].content)
    assert not is_list(said, choices=True), said
    # Every word stays: only the comma between a time and its price became "for".
    assert said.replace(" for ", ", ") in draft
    assert model.calls == 1


@pytest.mark.parametrize(
    "said",
    [
        "Monday at 3pm, 4 or 5, which suits? Or 6pm, 7pm, or 8pm, if later works, or Tuesday.",
        "Sharp and Co. at 11am, 1.2 km away, QuickClips at 11am, 2 km, or Newstead, 3 km.",
    ],
)
def test_bk03_an_hour_or_a_distance_after_a_time_is_never_made_a_price(said: str) -> None:
    assert spoken_reply(said) == said


# --- RE-07: a reply in another language keeps the spoken form ------------------------------------

RE07_DRAFTS = [
    # The rerun's three replies, word for word: each was a Q05 failure ("24-hour time").
    (
        "В пятницу, 24 июля, Маркус свободен в 15:00. Подойдёт ваша обычная мужская стрижка у "
        "него в Sharp and Co. Barbers?",
        "Маркус свободен в 3 дня.",
    ),
    (
        "В пятницу, 24 июля, есть время в 12:30, 13:00 и 15:00. Остальные варианты на экране. "
        "Хотите обычную мужскую стрижку у Маркуса в Sharp and Co. Barbers?",
        "есть время в 12:30, час дня и 3 дня.",
    ),
    (
        "В пятницу, 24 июля, у Маркуса в Sharp and Co. Barbers есть время в 11:00, 12:30 и 15:00, "
        "остальные варианты на экране. Подойдёт ваша обычная мужская стрижка у него?",
        "есть время в 11:00, 12:30 и 3 дня,",
    ),
]


@pytest.mark.parametrize(("draft", "kept"), RE07_DRAFTS)
async def test_re07_a_reply_in_russian_says_no_24_hour_time(
    spoken: pytest.MonkeyPatch, draft: str, kept: str
) -> None:
    assert "24-hour time" in banned_forms(draft), "the baseline failed Q05"
    model = _Scripted([AIMessage(content=draft)])
    graph = build_graph(
        StubBackend(now=NOW), checkpointer=InMemorySaver(), model_factory=lambda t, x: model
    )
    result = await graph.ainvoke(
        {
            "messages": [HumanMessage(content="Можно записаться на стрижку в пятницу?")],
            "pending_confirmation": None,
        },
        config=_config("u1:r9-re07"),
    )

    said = str(result["messages"][-1].content)
    assert banned_forms(said) == [], said
    assert kept in said, said
    assert model.calls == 1


@pytest.mark.parametrize(
    ("said", "heard"),
    [
        (
            "Your gym runs 18:00–19:00, then dinner at 19:30.",
            "Your gym runs 6pm–7pm, then dinner at 7:30pm.",
        ),  # noqa: E501
        ("Он свободен в 20:00.", "Он свободен в 8 вечера."),
        ("Вільно о 15:00.", "Вільно о 3pm."),
        ("Free at 9:00 or 12:30, or at 3pm.", "Free at 9:00 or 12:30, or at 3pm."),
        ("Flight 13:00:00 UTC", "Flight 13:00:00 UTC"),
    ],
)
def test_re07_only_a_24_hour_clock_time_changes(said: str, heard: str) -> None:
    assert spoken_reply(said) == heard
