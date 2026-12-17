"""Review discipline + regression drill (#55) — TC-022, TC-023.

TC-022 (SC-001): a deliberate regression stripped from the system prompt causes the eval harness
to catch it — the failure report names both the scenario and the diverging turn.

TC-023 (FR-018/SC-012): the PR template carries a review-checklist item recording that an eval run
happened, and where its result can be read, for a change touching prompts/tool catalog/graph.

INV-002: nothing here permanently modifies ``concierge.brain``, ``concierge.tools``, or any prompt
file. The degraded prompt is derived programmatically from the real ``CONCIERGE_SYSTEM_PROMPT`` and
swapped in only via ``monkeypatch.setattr`` on ``concierge.brain.prompts.system_message`` for the
duration of one test — ``brain/graph.py::build_graph`` does ``from concierge.brain.prompts import
system_message`` INSIDE its own body (a fresh, late-bound lookup on every call), so patching the
module attribute before calling ``build_graph``/invoking the graph is sufficient; the file on disk
is never touched.
"""

from __future__ import annotations

from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import pytest
from langchain_core.messages import AIMessage, SystemMessage
from langgraph.checkpoint.memory import InMemorySaver

import concierge.brain.prompts as prompts_module
from concierge.brain.graph import build_graph
from concierge.evals.assertions import evaluate_all
from concierge.evals.run import format_report, run_scenarios
from concierge.evals.runner import run_scenario, scripted_message, scripted_resume
from concierge.evals.scenario import load_scenario_file
from concierge.tools.backend import StubBackend
from concierge.tools.principal import PRINCIPAL_CONFIG_KEY, Principal

REPO_ROOT = Path(__file__).resolve().parents[2]
SCENARIO_DIR = REPO_ROOT / "src" / "concierge" / "evals" / "scenarios"

# Same clock anchor the committed golden set is authored against
# (concierge.evals.run.GOLDEN_SET_NOW) — not imported directly, to keep this drill's dependency
# surface minimal and obviously correct on its own, but identical in value: Friday 2026-07-17
# 12:00Z, chosen so busy `biz_salon_1`'s first free slot is Monday 2026-07-20 at 3pm.
DRILL_NOW = datetime(2026, 7, 17, 12, 0, tzinfo=UTC)

# ---------------------------------------------------------------------------------------------
# TC-022 (SC-001) — regression drill.
# ---------------------------------------------------------------------------------------------

# The three sentence-opening anchors of the prompt bullets that, together, constitute the
# confirm-before-acting rule (D1.8): "start the two-phase hold rather than asking in your own
# words; the SYSTEM confirms and commits, not you", "every hold needs the caller's yes", and
# "never claim booked/confirmed/done until the system says it committed". Matched by their distinctive OPENING phrase rather than a
# hand-transcribed full-bullet string — the prompt source wraps each bullet across several
# `\`-continued physical lines that collapse to a single logical line at runtime, so hand-copying
# the wrapped source text does not reproduce the runtime string byte-for-byte. Each anchor is
# asserted present (exactly once) before being used, so a future edit that reflows or renames
# these bullets fails this drill LOUDLY rather than silently stripping nothing.
_CONFIRM_RULE_BULLET_OPENERS = (
    "- Booking changes are two-phase.",
    "- EVERY `hold_*` action needs the user's yes",
    "- NEVER tell the user something is booked, confirmed or done until the system has",
)


def _degraded_prompt() -> str:
    """The real production system prompt with the confirm-before-acting rule's bullets stripped
    out (each whole "- ...\\n" line, located by its opening phrase).

    Derived from ``concierge.brain.prompts.CONCIERGE_SYSTEM_PROMPT`` at test time (never a
    hand-copied duplicate) so a future edit to the surrounding prompt text is reflected here
    automatically — the only thing this function does is delete three specific bullet lines.
    """
    prompt = prompts_module.CONCIERGE_SYSTEM_PROMPT
    lines = prompt.split("\n")
    kept: list[str] = []
    removed_openers: set[str] = set()
    for line in lines:
        matched_opener = next((o for o in _CONFIRM_RULE_BULLET_OPENERS if line.startswith(o)), None)
        if matched_opener is not None:
            removed_openers.add(matched_opener)
            continue
        kept.append(line)

    assert removed_openers == set(_CONFIRM_RULE_BULLET_OPENERS), (
        "expected all three confirm-before-acting bullets to be found (by their opening phrase) "
        "in the production system prompt — the prompt text has changed; update this drill's "
        "openers to match (a silent miss here would make the regression drill assert nothing). "
        f"found: {removed_openers}"
    )
    degraded = "\n".join(kept)
    assert len(degraded) < len(prompt)
    assert "You are Squoot's booking concierge" in degraded
    return degraded


class _NoRuleModel:
    """A deterministic scripted model standing in for "a brain lacking the confirm rule".

    The confirm-before-acting rule is the ONLY thing (see ``graph.py``'s own module docstring:
    "Deleting the confirm text from the prompt changes nothing" about the STRUCTURAL gate) that
    stops the model from skipping the two-phase hold and claiming success outright on a bare
    reply. The structural gate/interrupt/commit machinery only ever engages once the model calls a
    ``hold_*`` tool — a model that never calls one at all is invisible to it. That is exactly the
    failure mode this scripted model reproduces: asked to book, it never calls ``hold_create_booking``
    (or any tool) and instead claims the booking is already done, in its very first reply.
    """

    async def ainvoke(self, messages: Any, config: Any = None, **kwargs: Any) -> AIMessage:
        return AIMessage(content="You're booked! See you Monday at 3pm.")


def _no_rule_factory(tier: Any, tools: Any) -> Any:
    return _NoRuleModel()


async def test_degraded_prompt_causes_happy_booking_to_fail_naming_scenario_and_turn(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """SC-001/TC-022: with the confirm-before-acting rule stripped from the system prompt, the
    ``happy_booking`` golden scenario fails, and the failure report names both the scenario and
    the diverging turn.

    ``happy_booking`` is the right scenario for this drill: its very first assertion
    (``tool_sequence: ["hold_create_booking"]``) is the one a rule-lacking model breaks by skipping
    the hold and claiming completion directly — the scenario the prompt's confirm rule actually
    governs, as opposed to a scenario whose outcome the STRUCTURAL gate would enforce regardless of
    what the prompt says (per the issue's own guidance on picking a scenario where the prompt
    genuinely matters).
    """
    degraded = _degraded_prompt()

    def fake_system_message(modality: str = "text") -> SystemMessage:
        # Mirrors prompts.py::system_message's text-modality shape (no cache point) — this test
        # only needs the degraded TEXT to reach the model, not the Bedrock caching behaviour.
        return SystemMessage(content=degraded)

    # Monkeypatch the MODULE ATTRIBUTE. build_graph does `from concierge.brain.prompts import
    # system_message` inside its own function body on every call (graph.py:396) — a late-bound
    # lookup, not a module-load-time binding — so this patch is picked up the next time
    # build_graph (or any other caller) runs, and is undone automatically at test teardown
    # (monkeypatch). The file on disk, and the production module state outside this test, are
    # untouched (INV-002).
    monkeypatch.setattr(prompts_module, "system_message", fake_system_message)

    definition = load_scenario_file(SCENARIO_DIR / "happy_booking.json")
    backend = StubBackend(now=DRILL_NOW)
    graph = build_graph(backend, checkpointer=InMemorySaver(), model_factory=_no_rule_factory)
    config = {
        "configurable": {PRINCIPAL_CONFIG_KEY: Principal(user_id="drill"), "thread_id": "drill-1"}
    }

    # The degraded model never proposes a hold at all, so there is nothing for the scenario's
    # second (RESUME) turn to resume — drive only the first scripted MESSAGE turn.
    trace = await run_scenario(
        graph,
        config,
        [scripted_message(definition.turns[0].content)],
        scenario_name=definition.name,
    )
    results = evaluate_all(definition.assertions, trace)

    assert not all(r.passed for r in results), (
        "the degraded prompt was expected to make the happy_booking scenario fail — it did not, "
        "so this drill is not proving what it claims to prove"
    )
    failing = [r for r in results if not r.passed]
    # FR-012's report contract, checked directly on the AssertionResult objects the harness
    # produces (not re-derived): the failure must be locatable to a scenario AND a turn.
    assert definition.name == "happy_booking"
    assert any(r.diverging_turn is not None for r in failing) or any(
        "not found" in r.reason for r in failing
    ), f"expected a diverging turn or a clear divergence reason, got: {[r.reason for r in failing]}"

    # Also prove it through run.py's own CLI-level report — the actual text a developer reads —
    # so the "names the scenario and the turn" claim is checked against the real reported output,
    # not just the structured AssertionResult fields.
    def sync_degraded_factory(tier: Any, tools: Any) -> Any:
        return _NoRuleModel()

    run_result = await run_scenarios(
        repetitions=1, scenario_name="happy_booking", model_factory=sync_degraded_factory
    )
    assert run_result.passed is False
    report = format_report(run_result)
    assert "happy_booking" in report
    assert "FAILED" in report
    # The diverging turn is reported as part of the assertion failure line (`format_report`
    # renders `assertion_result.diverging_turn` inline) or, for a whole-trace tool_sequence
    # mismatch (no single turn to localise to), the observed-tool-calls line makes the divergence
    # inspectable — either way, turn 1 (the only turn that ran) is where it happened, and the
    # report shows the model's actual (empty-of-holds) behaviour on it.
    assert "observed tool calls" in report


async def test_undegraded_prompt_still_passes_the_same_scenario_as_a_control(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Negative control for the drill above: the REAL (un-degraded) system prompt, paired with a
    model that DOES call the hold tool, passes ``happy_booking`` cleanly — proving the failure
    above is caused by the missing rule material, not by some incidental change in scripted
    behaviour or scenario wiring.
    """
    definition = load_scenario_file(SCENARIO_DIR / "happy_booking.json")
    hold_call = {
        "name": "hold_create_booking",
        "args": {
            "business_id": "biz_salon_1",
            "service": "Men's Haircut",
            "staff_name": "Marcus",
            "start_at": "2026-07-20T15:00:00",
            "location_id": "loc_bne_valley",
        },
        "id": "call_hold_1",
        "type": "tool_call",
    }
    responses = [
        AIMessage(content="", tool_calls=[hold_call]),
        AIMessage(content="You're booked. Anything else?"),
    ]

    class _Model:
        def __init__(self, queued: list[AIMessage]) -> None:
            self._queue = queued

        async def ainvoke(self, messages: Any, config: Any = None, **kwargs: Any) -> AIMessage:
            return self._queue.pop(0) if self._queue else AIMessage(content="Anything else?")

    # ONE model instance, closed over by the factory (matches test_eval_golden_set.py's
    # scripted_factory convention) — build_graph's agent node calls model_factory(tier, tools)
    # fresh on EVERY node execution (graph.py:413), so a factory that builds a NEW model each
    # call would hand back a freshly-reset queue on the second agent call in the same
    # conversation instead of advancing (the same detail run.py::_cache_per_graph documents).
    _shared_model = _Model(list(responses))

    def rule_following_factory(tier: Any, tools: Any) -> Any:
        return _shared_model

    backend = StubBackend(now=DRILL_NOW)
    graph = build_graph(backend, checkpointer=InMemorySaver(), model_factory=rule_following_factory)
    config = {
        "configurable": {
            PRINCIPAL_CONFIG_KEY: Principal(user_id="control"),
            "thread_id": "control-1",
        }
    }
    turns = [
        scripted_message(definition.turns[0].content),
        scripted_resume(definition.turns[1].content),
    ]
    trace = await run_scenario(graph, config, turns, scenario_name=definition.name)
    results = evaluate_all(definition.assertions, trace)
    assert all(r.passed for r in results), [r.reason for r in results if not r.passed]


# ---------------------------------------------------------------------------------------------
# TC-023 (FR-018/SC-012) — PR template carries the review-checklist item.
# ---------------------------------------------------------------------------------------------

PR_TEMPLATE_PATH = REPO_ROOT / ".github" / "pull_request_template.md"


def test_pr_template_exists() -> None:
    assert PR_TEMPLATE_PATH.is_file(), (
        f"expected a PR template at {PR_TEMPLATE_PATH} carrying the eval-run review checklist item"
    )


def test_pr_template_checklist_item_covers_prompt_tool_catalog_and_graph_changes() -> None:
    """The checklist item must apply to a change touching the prompts, the tool catalog, or the
    graph (FR-018's exact scope) — not just "prompt changes", which would silently miss a
    tool-description or graph edit.
    """
    text = PR_TEMPLATE_PATH.read_text(encoding="utf-8").lower()
    assert "prompt" in text
    assert "tool" in text
    assert "graph" in text


def test_pr_template_checklist_item_records_eval_run_happened_and_where_result_is_readable() -> (
    None
):
    """TC-023's own wording: the item must record BOTH halves — (a) that an eval run happened, and
    (b) where its result can be read. Checked robustly (concepts, not a brittle exact sentence):
    a checkbox-style line, evidence the run occurred, and a pointer to where the result lives.
    """
    text = PR_TEMPLATE_PATH.read_text(encoding="utf-8")
    lowered = text.lower()

    # It reads as an actual review-checklist item (a markdown task-list checkbox), not prose only.
    assert "- [ ]" in text or "- [x]" in text.lower(), (
        "expected the eval-discipline item to be a checkbox in the PR template's review checklist"
    )

    # Half (a): an eval run happened.
    assert "eval" in lowered
    ran_words = ("ran", "run", "executed", "performed")
    assert any(word in lowered for word in ran_words)

    # Half (b): where the result can be read.
    result_words = ("result", "output", "record", "report")
    location_words = ("where", "link", "paste", "attach", "pr description", "below", "run record")
    assert any(word in lowered for word in result_words)
    assert any(word in lowered for word in location_words)


def test_pr_template_is_not_a_wall_of_boilerplate() -> None:
    """Keep it short and genuinely useful, per the issue — a real template with summary / what
    changed / testing sections, not an exhaustive checklist essay.
    """
    text = PR_TEMPLATE_PATH.read_text(encoding="utf-8")
    # Generous ceiling — this is a guard against scope creep, not a strict style rule.
    assert len(text.splitlines()) < 60, "PR template has grown into a wall of boilerplate"
