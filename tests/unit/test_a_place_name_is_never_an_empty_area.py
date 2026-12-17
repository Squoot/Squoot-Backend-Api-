"""A search the backend cannot run must be refused, never answered with an empty list.

Recorded call, 15 Sep 2026. The caller asked for Newstead. The brain sent `q=Newstead` to the
search route, which matches `b.name ILIKE` and nothing else — squoot_be's `search/handler.go`
accepts `q`, `lat`, `lng` and `radius_km`, and has NO city or suburb parameter at all. The route
answered 200 with zero rows, entirely correctly: no business is *called* Newstead. The caller was
then told:

    "There aren't any haircut providers listed exactly in Newstead today."

which is false. Three sat within a few kilometres. An empty result and a wrong question are
indistinguishable by the time only the list survives, so the wrong question is refused where its
shape is still visible — in the tool, before the backend is called.

The prompt already forbade this and the model did it anyway; that is why the guard is in the tool
and not only in prose.

The search has since gained `area`: the backend resolves a named place (`place=`) to a geometry.
So the refusal no longer says a place cannot be searched — it says a place goes in `area`, which
is the one retry that works.

The second class here is the same failure told a different way: when an internal step fails, the
caller was offered a choice between internal remedies —

    "I can retry the business timezone resolution before searching, or search near Newstead"

— a question no caller can answer, about machinery they cannot see.
"""

from __future__ import annotations

import asyncio
from typing import Any

from concierge.tools import _place_name_refusal
from concierge.tools.principal import PRINCIPAL_CONFIG_KEY, Principal


class TestAPlaceNameIsRefusedNotSearched:
    def test_a_place_phrase_is_refused(self) -> None:
        """The incident in one assertion."""
        refusal = _place_name_refusal("near Newstead")
        assert refusal is not None
        assert "BUSINESS NAME only" in refusal

    def test_the_refusal_forbids_reporting_an_empty_area(self) -> None:
        """Refusing is only half of it — the model must not translate the refusal into "nothing
        there", which is the exact sentence the caller heard."""
        refusal = _place_name_refusal("in the Newstead area")
        assert refusal is not None
        assert "Do not report an empty area" in refusal

    def test_the_refusal_names_what_can_be_done_instead(self) -> None:
        """A model told only "no" invents the next thing to try. The place belongs in `area`."""
        refusal = _place_name_refusal("the Newstead suburb")
        assert refusal is not None
        assert "as `area`" in refusal
        # The old claim is false now, and a model told it refuses a search that would work.
        assert "not supported" not in refusal

    def test_a_real_business_name_is_not_refused(self) -> None:
        """The guard must not break name search, which is what `q` is actually for."""
        assert _place_name_refusal("Fortitude Hair Co.") is None
        assert _place_name_refusal("New Farm Barbers") is None

    def test_an_empty_query_is_not_refused(self) -> None:
        """Empty is the NORMAL case — it means "everything near the caller"."""
        assert _place_name_refusal("") is None
        assert _place_name_refusal("   ") is None

    def test_a_bare_ambiguous_token_is_allowed_through(self) -> None:
        """ "Newstead" alone could be either a suburb or a salon named after one. Deliberately not
        refused: being wrong here costs one refusal the caller can correct, and refusing a real
        business name costs them the search."""
        assert _place_name_refusal("Newstead") is None


class TestTheRefusalReachesTheModelInsteadOfTheBackend:
    def test_the_tool_refuses_before_any_backend_call(self) -> None:
        """Asserted through the real tool, not the helper: a guard that is never reached is not a
        guard. The backend below raises if it is touched at all."""
        called: list[str] = []

        class _Backend:
            async def search_providers(self, *a: Any, **k: Any) -> Any:
                called.append("search")
                raise AssertionError("the backend must never see a place-name query")

        from concierge.tools import build_tools

        tool = next(t for t in build_tools(_Backend()) if t.name == "search_providers")
        result = asyncio.run(
            tool.ainvoke(
                {"query": "near Newstead"},
                config={"configurable": {PRINCIPAL_CONFIG_KEY: _principal()}},
            )
        )

        assert called == []
        assert isinstance(result, str)
        assert "BUSINESS NAME only" in result


class TestInternalsAreNeverOfferedToTheCaller:
    @staticmethod
    def _rule() -> str:
        from concierge.brain.prompt_rules import RULES

        return next(r.text for r in RULES if r.id == "grounding.relay-tool-refusals-plainly")

    def test_the_rule_forbids_describing_internals(self) -> None:
        assert "Never describe your internals" in self._rule()

    def test_the_rule_forbids_asking_the_caller_to_choose_between_them(self) -> None:
        """What the caller actually heard: "retry the business timezone, or search now?"."""
        rule = self._rule()
        assert "ask the caller to choose between them" in rule
        assert "timezone lookup" in rule

    def test_the_rule_says_to_pick_the_next_step_itself(self) -> None:
        assert "pick the next step yourself" in self._rule()


def _principal() -> Principal:
    return Principal(user_id="u1", businesses=(), access_token="t")
