"""FR-007/FR-008: the delegation token's scope claim actually gates a tool call (TC-012, TC-013).

Three cases, which must not be confused (see issue #118):
  - no scope claim at all              -> allow (front door does not mint scopes yet)
  - claim present, missing the scope   -> refuse
  - claim present, has the scope       -> allow

``Principal.has_scope`` (``tools/principal.py``) already implements this correctly; this module
proves it is actually wired into the tool wrappers in ``tools/__init__.py``, which it was not
before T-4b.
"""

from __future__ import annotations

from datetime import UTC, datetime

from concierge.tools import build_tools
from concierge.tools.backend import StubBackend
from concierge.tools.principal import PRINCIPAL_CONFIG_KEY, Principal

NOW = datetime(2026, 8, 21, 9, 0, tzinfo=UTC)


def _tool(name: str):
    return {t.name: t for t in build_tools(StubBackend(now=NOW))}[name]


def _config(principal: Principal) -> dict:
    # thread_id (#119/FR-020): every real graph invocation carries one (brain/graph.py's own
    # _thread_id fails closed the same way) — added here so the allow-path cases below, which now
    # reach the handle-substitution seam, exercise that seam under a realistic config rather than
    # one only a hand-built unit test would ever produce.
    return {"configurable": {PRINCIPAL_CONFIG_KEY: principal, "thread_id": "u1:scope-test"}}


# --- TC-012: claim present but missing the required scope -> refuse, as text --------------------


async def test_tc012_scope_claim_present_but_missing_required_scope_is_refused() -> None:
    """FR-007: a token that carries a scope claim which omits the tool's required scope is
    refused. The refusal must be a plain string (the model's refusal channel), never a raised
    ``PermissionError`` -- that exception means "no principal at all" and is a system fault, not
    a scope refusal.
    """
    principal = Principal(user_id="u1", scopes=frozenset({"bookings:read"}))
    tool = _tool("search_providers")  # requires availability:read
    result = await tool.ainvoke({"query": ""}, config=_config(principal))
    assert isinstance(result, str)
    assert "scope" in result.lower()


async def test_tc012_hold_tool_refusal_is_text_not_none_artifact() -> None:
    """The hold_* pair uses content_and_artifact; a scope refusal must come back as
    (text, None) like every other caught refusal, never raise.
    """
    principal = Principal(user_id="u1", scopes=frozenset({"availability:read"}))
    tool = _tool("hold_create_booking")  # requires bookings:write
    result = await tool.ainvoke(
        {
            "business_id": "biz_salon_1",
            "service": "Men's Haircut",
            "staff_name": "Alex",
            "start_at": NOW,
            "location_id": "loc_bne_valley",
        },
        config=_config(principal),
    )
    # content_and_artifact tools return the content string via ainvoke by default.
    assert isinstance(result, str)
    assert "scope" in result.lower()


# --- TC-013: no scope claim at all -> allow (front door does not mint scopes yet) ----------------


async def test_tc013_absent_scope_claim_allows_the_call() -> None:
    """FR-008: a principal with an empty ``scopes`` set (today's normal token) is not refused --
    the absence of a claim is not read as a denial. This is the easy-to-lose case: it looks like
    "nothing happens" and is exactly what a future tightening would break.
    """
    principal = Principal(user_id="u1")  # scopes defaults to empty frozenset
    tool = _tool("search_providers")
    result = await tool.ainvoke({"query": ""}, config=_config(principal))
    assert not (isinstance(result, str) and "scope" in result.lower())


async def test_tc013_scope_claim_with_required_scope_allows_the_call() -> None:
    """FR-008a control case: a claim that actually carries the required scope is allowed."""
    principal = Principal(user_id="u1", scopes=frozenset({"availability:read"}))
    tool = _tool("search_providers")
    result = await tool.ainvoke({"query": ""}, config=_config(principal))
    assert not (isinstance(result, str) and "scope" in result.lower())


# --- The inherited three-tool question: current_date/where_am_i/end_call call no backend --------


async def test_tc013_end_call_works_with_a_token_that_omits_every_scope() -> None:
    """A caller whose token carries a scope claim omitting ALL four ADR-0013 scopes must still be
    able to end the call -- these three tools reach no backend endpoint and are exempted from the
    scope check entirely (see the no-scope-required set in tools/__init__.py), rather than being
    mapped to a scope they don't actually need. Regression guard for the issue #118 comment.
    """
    # A non-empty scopes claim that omits every real scope name proves the exemption, not merely
    # the "absent claim" allow-path already covered by TC-013 above.
    principal = Principal(user_id="u1", scopes=frozenset({"unrelated:scope"}))
    tool = _tool("end_call")
    result = await tool.ainvoke({}, config=_config(principal))
    assert result == {"ended": True}


async def test_tc013_current_date_and_where_am_i_work_with_a_token_that_omits_every_scope() -> None:
    principal = Principal(user_id="u1", scopes=frozenset({"unrelated:scope"}))
    current_date = _tool("current_date")
    where_am_i = _tool("where_am_i")
    date_result = await current_date.ainvoke({}, config=_config(principal))
    location_result = await where_am_i.ainvoke({}, config=_config(principal))
    assert not (isinstance(date_result, str) and "scope" in date_result.lower())
    assert location_result == {"known": False}
