"""``tool_args`` grades the identifier the model PICKED, read through the conversation's handle map.

Since the vendor boundary (FR-017/INV-003) the model never sees a raw ``business_id``: every
search result carries an opaque handle, and the model passes that handle back. A scenario that
asserts ``"business_id": "biz_salon_1"`` means "the model chose Sharp and Co.", and compared
against the handle string it failed every run — on a model that had chosen correctly. The grader
now resolves an identifier-field handle through the conversation's own map before comparing, so
the assertion keeps its meaning. What it must never do is pass a handle it cannot resolve: an
unknown handle, or one minted in another conversation, still fails, as does the right shape
pointing at the wrong business.

The handles are resolved once, at the async boundary in ``run.py``, and carried on the trace —
evaluation stays a pure function of (assertion, trace) (INV-004), exactly like ``judged``.
"""

from __future__ import annotations

import json
from collections.abc import Callable
from typing import Any

import pytest
from langchain_core.messages import AIMessage, ToolMessage

from concierge.evals import run as run_module
from concierge.evals.assertions import ToolArgsAssertion, evaluate
from concierge.evals.run import SCENARIOS_DIR
from concierge.evals.scenario import load_scenario_file
from concierge.evals.trace import RunTrace, ToolCallTrace, TurnKind, TurnTrace
from concierge.tools.handles import InMemoryHandleStore

Response = AIMessage | Callable[[list[Any]], AIMessage]


class PickingModel:
    """A scripted model whose later responses may read what the tools returned — so it can pass
    back the handle a search really issued, the way a real model does."""

    def __init__(self, responses: list[Response]) -> None:
        self._responses = list(responses)

    async def ainvoke(self, messages: Any, config: Any = None, **kwargs: Any) -> AIMessage:
        if not self._responses:
            return AIMessage(content="You're booked. Anything else?")
        response = self._responses.pop(0)
        return response(list(messages)) if callable(response) else response


def _found(messages: list[Any], name: str) -> dict[str, Any]:
    """The provider called ``name`` in the most recent search result the model was shown."""
    for message in reversed(messages):
        if isinstance(message, ToolMessage) and message.name == "search_providers":
            providers = json.loads(str(message.content))
            if isinstance(providers, dict):
                providers = providers["providers"]
            return next(p for p in providers if p["name"] == name)
    raise AssertionError("no search result to pick from")


def _hold_at(name: str) -> Callable[[list[Any]], AIMessage]:
    def respond(messages: list[Any]) -> AIMessage:
        venue = _found(messages, name)
        assert venue["business_id"].startswith("h_"), "the search leaked a raw identifier"
        args = {
            "business_id": venue["business_id"],
            "location_id": venue["location_id"],
            "service": "Men's Haircut",
            "staff_name": "Marcus",
            "start_at": "2026-07-20T15:00:00+10:00",
        }
        return AIMessage(
            content="",
            tool_calls=[{"name": "hold_create_booking", "args": args, "id": "hold-1"}],
        )

    return respond


def _search(args: dict[str, Any]) -> AIMessage:
    return AIMessage(
        content="", tool_calls=[{"name": "search_providers", "args": args, "id": "search-1"}]
    )


async def _run(scenario: str, responses: list[Response]) -> Any:
    model = PickingModel(responses)
    definition = load_scenario_file(SCENARIOS_DIR / f"{scenario}.json")
    return await run_module._run_one_repetition(
        definition, 0, model_factory=lambda tier, tools: model
    )


def _failures(result: Any) -> list[str]:
    return [r.reason for r in result.assertion_results if not r.passed]


@pytest.mark.parametrize("scenario", ["happy_booking", "named_provider_skips_shortlist"])
async def test_the_handle_of_the_business_it_names_passes(scenario: str) -> None:
    result = await _run(scenario, [_search({"query": "Sharp"}), _hold_at("Sharp and Co. Barbers")])
    assert result.passed, _failures(result)


async def test_the_handle_of_another_business_fails() -> None:
    # QuickClips has Marcus-free afternoons too, so the hold itself succeeds: only the grader can
    # tell the model booked the wrong shop.
    result = await _run(
        "happy_booking", [_search({"area": "Brisbane"}), _hold_at("QuickClips Express")]
    )

    assert not result.passed
    failed = [r for r in result.assertion_results if not r.passed]
    assert [type(r.assertion) for r in failed] == [ToolArgsAssertion], _failures(result)
    assert "biz_salon_2" in failed[0].reason


# --- the evaluator itself, on hand-built traces ------------------------------------------------

EXPECTED = ToolArgsAssertion(
    tool="hold_create_booking", expected_args={"business_id": "biz_salon_1", "staff_name": "Marcus"}
)


def _trace(business_id: str, resolved: dict[str, str]) -> RunTrace:
    call = ToolCallTrace(
        name="hold_create_booking",
        args={"business_id": business_id, "staff_name": "Marcus"},
        tool_call_id="hold-1",
        result_content="",
    )
    turn = TurnTrace(turn_index=1, kind=TurnKind.MESSAGE, caller_input="book", tool_calls=[call])
    return RunTrace(scenario_name="s", turns=[turn], resolved_handles=resolved)


def test_a_resolved_handle_is_compared_as_the_identifier_it_stands_for() -> None:
    assert evaluate(EXPECTED, _trace("h_abc", {"h_abc": "biz_salon_1"})).passed


def test_an_unresolvable_handle_fails_and_says_so() -> None:
    result = evaluate(EXPECTED, _trace("h_abc", {}))
    assert not result.passed
    assert "h_abc" in result.reason and "unresolvable" in result.reason


def test_a_raw_identifier_is_still_compared_as_it_was() -> None:
    assert evaluate(EXPECTED, _trace("biz_salon_1", {})).passed
    assert not evaluate(EXPECTED, _trace("biz_salon_2", {})).passed


def test_a_non_identifier_field_is_never_resolved() -> None:
    assertion = ToolArgsAssertion(tool="hold_create_booking", expected_args={"staff_name": "x"})
    trace = _trace("biz_salon_1", {"Marcus": "x"})
    assert not evaluate(assertion, trace).passed


async def test_only_this_conversations_handles_are_resolved() -> None:
    store = InMemoryHandleStore()
    mine = (await store.substitute("this", {"business_id": "biz_salon_1"}))["business_id"]
    theirs = (await store.substitute("other", {"business_id": "biz_salon_1"}))["business_id"]

    for handle, should_pass in ((mine, True), (theirs, False)):
        trace = _trace(handle, {})
        await run_module._resolve_handles(trace, store, "this")
        assert evaluate(EXPECTED, trace).passed is should_pass, handle
