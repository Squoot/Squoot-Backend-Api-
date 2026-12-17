"""A place the concierge could not search is never reported as a place with nothing in it.

Recorded call, 15 Sep 2026, 08:57–09:00. The caller asked for Newstead three times and was asked
"which area?" four times, then told: *"I couldn't find any providers when searching everywhere for
'haircut' near Newstead."* Three sit within a few kilometres.

Two faults, one on each side of the tool call.

**The position never arrived.** The PTT client sent `X-Timezone` on `POST /webrtc/offer` and never
`X-User-Location` — it did not call `getCurrentPosition()` at all. So `_location_header` returned
None, `_describe_where(None)` returned "" and the "search near them by default" line was never
seeded, and every one of the 14 searches in that call went out with no `lat`/`lng`. The agent
asking where the caller was is the one honest thing in the transcript.

**The empty result was spoken as a fact.** `q` matches `b.name ILIKE` and nothing else, so
`q=Newstead` is a truthful "no business is CALLED Newstead" that reads exactly like "there is
nothing in Newstead". `_place_name_refusal` did not fire: it only catches a MULTI-WORD query
carrying a place word, and "Newstead" is one token.

The bare token cannot be refused before the call — nothing distinguishes "Newstead" from
"Kwikcuts" by shape, and refusing every lone word breaks searching by a real business name (the
suite's own `query="salon"` proves it). It CAN be caught after: the combination of a name query,
an empty result, and no position or area to bound it is the ambiguous state, and that is what
these tests pin. Since the search gained `area` (the backend resolves a named place), the way out
is no longer "ask for a business name or a location" but "search that word as a place".
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest

from concierge.config import LOCATION_CONFIG_KEY
from concierge.tools import build_tools
from concierge.tools.backend import StubBackend
from concierge.tools.handles import InMemoryHandleStore
from concierge.tools.principal import PRINCIPAL_CONFIG_KEY, Principal


def _config(location: tuple[float, float] | None = None) -> dict[str, Any]:
    configurable: dict[str, Any] = {
        PRINCIPAL_CONFIG_KEY: Principal(user_id="u1", access_token="t"),
        "thread_id": "t1",
    }
    if location is not None:
        configurable[LOCATION_CONFIG_KEY] = location
    return {"configurable": configurable}


class _EmptyBackend(StubBackend):
    """Finds nothing, however it is asked — the `q=Newstead` case exactly."""

    async def search_providers(self, *args: Any, **kwargs: Any) -> list:
        return []


def _search_tool(backend: Any = None):
    tools = build_tools(backend or _EmptyBackend(), handle_store=InMemoryHandleStore())
    return {t.name: t for t in tools}["search_providers"]


class TestAnEmptyNameSearchWithNowhereToFallBack:
    @pytest.mark.asyncio
    async def test_it_refuses_instead_of_returning_an_empty_list(self) -> None:
        """The incident in one assertion: an empty list is what the model turned into a fact."""
        result = await _search_tool().ainvoke({"query": "Newstead"}, config=_config())

        assert isinstance(result, str)
        assert "DO NOT say the place is empty" in result
        assert "business NAME only" in result

    @pytest.mark.asyncio
    async def test_the_refusal_says_what_can_actually_be_done(self) -> None:
        """A model told only "no" invents the next thing to try — it did, four times. The one
        retry that works now is searching the word as a place."""
        result = await _search_tool().ainvoke({"query": "Newstead"}, config=_config())
        assert "area='Newstead'" in result

    @pytest.mark.asyncio
    async def test_it_does_not_fire_when_an_area_bounded_the_search(self) -> None:
        """A name searched INSIDE a named area that finds nothing is an ordinary answer about that
        area — nothing was mis-asked, so there is nothing to redirect."""
        result = await _search_tool().ainvoke(
            {"query": "Kwikcuts", "area": "Fortitude Valley"}, config=_config()
        )
        assert result == []

    @pytest.mark.asyncio
    async def test_it_does_not_fire_when_the_caller_position_is_known(self) -> None:
        """With coordinates the model can just search near them, so an empty name search is
        recoverable and must stay an ordinary empty result."""
        result = await _search_tool().ainvoke(
            {"query": "Newstead"}, config=_config((-27.4833, 153.0117))
        )
        assert result == []

    @pytest.mark.asyncio
    async def test_an_empty_query_is_an_ordinary_empty_result(self) -> None:
        """Searching near the caller and finding nothing is a real answer about a real area —
        nothing was mis-asked, so nothing is refused."""
        located = _config((-27.4833, 153.0117))
        assert await _search_tool().ainvoke({"query": ""}, config=located) == []

    @pytest.mark.asyncio
    async def test_a_name_search_that_FINDS_something_is_never_refused(self) -> None:
        """The guard must not cost a caller a search for a business that exists. `query="salon"`
        is the suite's own case: a lone token that is a business word, not a place."""
        found = await _search_tool(StubBackend()).ainvoke({"query": "Barber"}, config=_config())
        assert isinstance(found, list) and found


class TestThePromptForbidsClaimingAnUnsearchedPlaceIsEmpty:
    @staticmethod
    def _rule() -> str:
        from concierge.brain.prompt_rules import RULES

        return next(r.text for r in RULES if r.id == "discovery.know-where-to-search")

    def test_it_sends_a_named_place_as_the_area(self) -> None:
        """The search can look up a place now, so the rule must stop saying it cannot — a model
        told "you cannot look up a place" refuses a search that would have worked."""
        rule = self._rule()
        assert "cannot look up a place" not in rule
        assert "A place the caller names goes in `area`" in rule
        # `radius_km` is described where it is passed: the search tool's own text.

    def test_it_forbids_widening_a_radius_silently(self) -> None:
        rule = self._rule()
        assert "never widen without telling them" in rule

    def test_it_forbids_reporting_a_place_it_could_not_search(self) -> None:
        rule = self._rule()
        assert "never say a place has nothing when you could not search it" in rule


class TestTheClientSendsTheCallersPosition:
    """The root cause: no coordinates ever reached the session.

    Asserted against the shipping page rather than a mock, because the defect was that a header
    was absent from the real request — a test of anything else would have passed throughout.
    """

    @staticmethod
    def _page() -> str:
        path = Path(__file__).resolve().parents[2] / "local-client" / "index.html"
        # `local-client/` is gitignored (it holds a pasted permission artifact), so CI never has
        # the page. Where it exists it is asserted; where it cannot exist there is nothing to assert.
        if not path.exists():
            pytest.skip("local-client/index.html is gitignored; present only on a dev machine")
        return path.read_text(encoding="utf-8")

    def test_the_page_asks_the_browser_where_the_caller_is(self) -> None:
        assert "getCurrentPosition" in self._page()

    def test_the_offer_carries_the_position_header(self) -> None:
        page = self._page()
        assert "X-User-Location" in page
        # Same request as the clock it sits beside; a header on any other call would not reach
        # `_location_header`, which reads the offer.
        assert page.index("X-User-Location") > page.index("/webrtc/offer")

    def test_an_unknown_position_omits_the_header_rather_than_sending_it_empty(self) -> None:
        """`_location_header` distinguishes absent from unparseable; only absent means "unknown"."""
        assert '...(coords ? { "X-User-Location": coords } : {})' in self._page()

    def test_the_call_still_dials_when_location_is_refused_or_slow(self) -> None:
        """A concierge that asks where you are is degraded; one that will not connect is broken.
        Every path through the geolocation block must resolve rather than reject."""
        page = self._page()
        assert "resolve(null)" in page
        assert "setTimeout(() => done(null)" in page
