"""The approval request, from the conversation (#274, feature ``voice-gateway-relay-only``, ai).

TC-024 / FR-033 (the request names the hold and what is approved, and holds no secret), TC-026 /
FR-035 (a paid hold brings the payment card, in place of the confirm card), TC-032 / TC-046 /
FR-041 / EC-007 (a further yes sends it again, never a line about the screen), TC-033 / FR-042 (a
booking is made only when the backend reads it confirmed), TC-044 / EC-005 (a decline leaves the
hold approvable) and INV-004 (nothing here carries a card number, PIN, token or biometric).

Through the real app and graph with a streaming scripted model and a spy backend, so what is
asserted is what the app is sent: ``action`` events checked against the vendored catalog.

Free holds: the request builder and the report reader are tested here, but a yes to a free hold
still commits as it always did. Requiring the approval for every commit is #275.
"""

from __future__ import annotations

import ast
import json
import re
from pathlib import Path
from typing import Any

import pytest

from concierge.agent_ui import approval_surface_id, hold_of_approval_surface
from concierge.agent_ui.actions import (
    approval_report_for,
    is_approval_report_action,
    payment_report_for,
    read_renderer_message,
    reduced_approval_report,
)
from concierge.agent_ui.cards import approval_request
from concierge.agent_ui.catalog import CATALOG_PATH, checked
from concierge.tools.contracts import BookingStatus
from concierge.tools.prepaid import (
    ApprovalReport,
    approval_facts,
    approval_report_from,
    approval_report_of,
    approval_request_sentence,
    booked_sentence,
    is_approval_report_shaped,
    keeps_hold_open,
    not_approved_sentence,
    payment_pending_sentence,
    stale_approval_sentence,
)

from ._a2ui import a2ui_messages, card_kinds, components
from .test_payment_report import ReportBackend, _held
from .test_payment_report import _answer as _graph_answer
from .test_payment_report_api import _Brain, claims_booking, kinds, report, words
from .test_prepaid_gate import NONE, _due, _gate

SRC = Path(__file__).resolve().parents[2] / "src" / "concierge"

# A property of the request whose name could hold something a card, a PIN, a token or a biometric
# check would put there (INV-004). ``paymentCard`` is the card the request brings, not card data.
_SECRET_NAME = re.compile(
    r"number|pan\b|pin\b|passcode|password|token|secret|biometric|face|cvv|cvc|expiry|iban",
    re.IGNORECASE,
)


def approval_report(
    hold_id: str,
    outcome: str = "not_approved",
    reason: str | None = None,
    *,
    surface: str | None = None,
    **extra: Any,
) -> dict[str, Any]:
    """The approval report the app sends from the approval request's own surface."""
    context: dict[str, Any] = {"hold_id": hold_id, "outcome": outcome}
    if reason is not None:
        context["reason"] = reason
    context.update(extra)
    return {
        "version": "1.0",
        "action": {
            "name": "approval_report",
            "surfaceId": surface or approval_surface_id(hold_id),
            "sourceComponentId": "root",
            "timestamp": "2026-12-01T10:00:00Z",
            "context": context,
        },
    }


def payment_report_from_approval(hold_id: str, outcome: str, **kw: Any) -> dict[str, Any]:
    """The payment report the app sends from the payment card the approval request brought."""
    body = report(hold_id, outcome, **kw)
    body["action"]["surfaceId"] = approval_surface_id(hold_id)
    return body


def actions_of(events: list[tuple[str, Any]]) -> list[Any]:
    return [data for name, data in events if name == "action"]


def approval_components(events: list[tuple[str, Any]]) -> list[dict[str, Any]]:
    return [
        c
        for data in actions_of(events)
        for c in components(data)
        if c.get("component") == "ApprovalRequest"
    ]


def confirm_of(events: list[tuple[str, Any]]) -> dict[str, Any]:
    return next(data for name, data in events if name == "confirm")


def every_key(value: Any) -> list[str]:
    if isinstance(value, dict):
        return [*value, *(k for v in value.values() for k in every_key(v))]
    if isinstance(value, list):
        return [k for v in value for k in every_key(v)]
    return []


# --- TC-024 / FR-033: the request, from the conversation ------------------------------------------


@pytest.mark.parametrize("how", ["typed", "voice", "book-tap"])
def test_tc024_a_yes_to_a_held_booking_sends_the_app_an_approval_request(how: str) -> None:
    from ._a2ui import book

    brain = _Brain()
    hold = brain.gate()

    if how == "book-tap":
        events = brain.post({"a2ui_action": book(hold)})
    else:
        headers = {"X-Modality": "voice"} if how == "voice" else {}
        events = brain.post({"message": "yes please"}, **headers)

    (request,) = approval_components(events)
    assert request["id"] == "root"
    assert request["holdId"] == hold
    assert request["holdAction"] == "create"
    assert request["service"] == "Men's Haircut"
    assert request["startAt"].startswith("2026-07-2")
    assert request["venueName"]  # the venue the backend resolved from the hold's business
    assert request["amountDue"] == {"amount": 110, "currency": "AUD"}
    assert request["payment"] == "due"
    # It is a squoot.concierge.v1 message the app can act on without a tap, on its own surface.
    (message,) = [
        m for data in actions_of(events) for m in a2ui_messages(data) if "createSurface" in m
    ]
    assert message["createSurface"]["surfaceId"] == approval_surface_id(hold)
    assert message["createSurface"]["catalogId"] == "squoot.concierge.v1"
    assert hold_of_approval_surface(message["createSurface"]["surfaceId"]) == hold
    # Nothing was booked, released or confirmed by saying yes: the app is the one that approves.
    assert brain.backend.calls.count("confirm_hold") == 0
    assert brain.backend.calls.count("release_hold") == 0
    assert brain.armed()


def test_tc024_the_request_carries_no_card_pin_token_or_biometric_field() -> None:
    brain = _Brain()
    brain.gate()
    events = brain.post({"message": "yes"})

    (request,) = approval_components(events)

    assert not [k for k in every_key(request) if _SECRET_NAME.search(k)], every_key(request)
    assert "paymentCard" in request  # the card it brings is named, never filled in with data
    assert set(request["paymentCard"]) <= {"method", "amountDue"}


def test_tc024_the_catalog_gives_the_request_no_field_for_a_secret() -> None:
    catalog = json.loads(CATALOG_PATH.read_text())
    component = catalog["components"]["ApprovalRequest"]

    assert set(component["required"]) == {"component", "holdId", "holdAction", "payment"}
    assert not [k for k in every_key(component["properties"]) if _SECRET_NAME.search(k)]
    assert component["properties"]["paymentCard"]["additionalProperties"] is False
    assert {"$ref": "#/components/ApprovalRequest"} in catalog["$defs"]["anyComponent"]["oneOf"]


def test_tc024_the_confirm_event_does_not_carry_the_approval_facts() -> None:
    brain = _Brain()
    brain.gate()

    confirm = confirm_of(brain.post({"message": "yes"}))

    assert "approval_request" not in confirm and "approval_open" not in confirm
    assert confirm["assistant_reply"] == approval_request_sentence(_due(110, 110))


def test_a_client_without_the_catalog_gets_the_sentence_and_no_card() -> None:
    brain = _Brain()
    brain.gate()

    events = brain.post({"message": "yes", "a2ui_capabilities": None})

    assert not actions_of(events)
    assert confirm_of(events)["assistant_reply"] == approval_request_sentence(_due(110, 110))


# --- TC-026 / FR-035: a paid hold brings the payment card, replacing the confirm card ---------------


def test_tc026_a_paid_hold_brings_the_payment_card_and_replaces_the_confirm_card() -> None:
    brain = _Brain()
    first = brain.post({"message": "book a Men's Haircut at 3pm"})
    hold = str(confirm_of(first)["hold_id"])
    assert "ConfirmBooking" in card_kinds(actions_of(first))

    events = brain.post({"message": "yes"})

    (request,) = approval_components(events)
    assert request["payment"] == "due"
    assert request["paymentCard"] == {
        "method": "app_chooses",
        "amountDue": {"amount": 110, "currency": "AUD"},
    }
    # In place of, never beside: the confirm card comes down and exactly one card goes up.
    assert card_kinds(actions_of(events)) == [f"deleteSurface:confirm-{hold}", "ApprovalRequest"]


def test_tc026_a_paid_hold_with_an_unreadable_quote_never_says_what_is_due() -> None:
    # The hold confirm refused it as prepayment_required, but no quote could be read: it is due,
    # and the request says no amount rather than a guess.
    facts = approval_facts(
        {
            "hold_id": "h1",
            "action": "create",
            "prepayment": {"status": "unknown"},
            "prepayment_required": True,
        }
    )
    assert facts["payment"] == "due" and "amount_due" not in facts
    request = approval_request(facts)
    assert checked(request, card="ApprovalRequest") is not None
    component = request[0]["createSurface"]["components"][0]
    assert component["paymentCard"] == {"method": "app_chooses"}
    assert "amountDue" not in component


# --- TC-032 / TC-046 / FR-041 / EC-007: a further yes sends it again -------------------------------


def test_tc032_a_further_yes_sends_the_approval_request_again_never_a_line_about_the_screen() -> (
    None
):
    brain = _Brain()
    hold = brain.gate()

    first = brain.post({"message": "yes"})
    second = brain.post({"message": "yes"})
    third = brain.post({"message": "yeah go ahead"}, **{"X-Modality": "voice"})

    for events in (first, second, third):
        (request,) = approval_components(events)
        assert request["holdId"] == hold
        said = confirm_of(events)["assistant_reply"]
        assert said == approval_request_sentence(_due(110, 110))
        assert "screen" not in said.lower() and "on your card" not in said.lower()
        assert "approval_request" not in confirm_of(events)
    # The first takes the confirm card down, a repeat takes the earlier request down: each lands
    # beside the sentence that says it was sent, not far up the chat.
    assert card_kinds(actions_of(first)) == [f"deleteSurface:confirm-{hold}", "ApprovalRequest"]
    for again in (second, third):
        assert card_kinds(actions_of(again)) == [
            f"deleteSurface:approve-{hold}",
            "ApprovalRequest",
        ]
    assert brain.backend.calls.count("confirm_hold") == 0
    assert brain.backend.calls.count("release_hold") == 0
    assert brain.armed()


def test_tc046_after_an_unclear_answer_the_next_yes_still_sends_the_request_again() -> None:
    brain = _Brain(extra_replies=[])
    hold = brain.gate()
    brain.post({"message": "yes"})

    events = brain.post({"message": "hmm"})

    # An unclear answer sends no new request and draws no confirm card back.
    assert not approval_components(events) and not actions_of(events)
    assert "approval_open" not in confirm_of(events)

    again = brain.post({"message": "yes"})
    (request,) = approval_components(again)
    assert request["holdId"] == hold
    assert brain.backend.calls.count("confirm_hold") == 0


async def test_tc032_through_the_graph_two_yeses_give_two_requests_for_the_same_hold() -> None:
    backend = ReportBackend(_due(20.0, 40.0))
    hold_id, config, model, graph = await _held(backend, "u1:a032", "voice")
    model_calls = model.calls

    first = await _graph_answer(graph, config, "yes")
    second = await _graph_answer(graph, config, "yes")

    for result in (first, second):
        gate = _gate(result)
        assert gate["approval_request"]["hold_id"] == hold_id
        assert gate["approval_request"]["payment"] == "due"
        assert gate["approval_request"]["amount_due"] == {"amount": 20.0, "currency": "AUD"}
        assert "screen" not in gate["assistant_reply"].lower()
    assert backend.count("confirm_hold") == 0 and backend.count("release_hold") == 0
    assert model.calls == model_calls  # the request is fixed text, not a model call


def _source_files() -> list[Path]:
    # The imported golden sets (``evals/golden/``) are the owner's test-case text, describing what
    # a caller may do on screen; nothing in them is ever said to a caller.
    golden = SRC / "evals" / "golden"
    return sorted(
        p
        for p in SRC.rglob("*")
        if p.suffix in {".py", ".json", ".md", ".txt"} and golden not in p.parents
    )


# The lines that told a caller to use the card on the screen, in any wording the old code used or
# that a rewrite would naturally reach for.
_CARD_ON_SCREEN_LINE = re.compile(
    r"(use|pay (with|on|using)|complete (it|this) (on|in|with))[^.\n\"']{0,30}"
    r"\bcard\b[^.\n\"']{0,20}\b(on|in|from) (your|the) (screen|phone|app)"
    r"|card on (your|the) screen"
    r"|on (your|the) screen[^.\n\"']{0,30}\bto (pay|approve|book)"
    r"|pay and book"
    r"|pay_on_card",
    re.IGNORECASE,
)

# D1 (voice-gateway-relay-only, spec-review round 2): no line points the caller at the screen, a
# card, a button or Confirm. A voice caller may have no screen at all, and the answer a caller
# gives is a spoken yes or no (ADR-0008), never a tap the brain tells them to make. On top of the
# card-on-screen wordings: telling them to tap, press, click or touch Confirm, a button or the
# screen, or a card; to look at the screen, a card or a button; "on your screen" or "on your
# phone" in any sentence; and "the card on screen".
_ON_SCREEN_LINE = re.compile(
    _CARD_ON_SCREEN_LINE.pattern
    + r"|\b(tap|press|click|touch|hit)\b[^.\n\"']{0,20}\b(confirm|button|screen)\b"
    + r"|\b(tap|press|click|touch|hit|use|look at|see)\b[^.\n\"']{0,12}"
    r"\b(the|your|that) (confirm |confirmation )?(card|button)\b"
    + r"|\bon your (screen|phone)\b"
    + r"|\bcard on screen\b"
    + r"|\blook at (your|the) screen\b",
    re.IGNORECASE,
)


def _string_literals(path: Path) -> list[tuple[int, str]]:
    """Every string a source file can say: each literal of a ``.py`` file but its docstrings (a
    bare string statement, which nothing ever sends), as ``(line, text)``; every line of any other
    file."""
    text = path.read_text()
    if path.suffix != ".py":
        return list(enumerate(text.splitlines(), start=1))
    tree = ast.parse(text)
    docstrings = {
        id(node.value)
        for node in ast.walk(tree)
        if isinstance(node, ast.Expr)
        and isinstance(node.value, ast.Constant)
        and isinstance(node.value.value, str)
    }
    return [
        (node.lineno, node.value)
        for node in ast.walk(tree)
        if isinstance(node, ast.Constant)
        and isinstance(node.value, str)
        and id(node) not in docstrings
    ]


def test_tc046_no_line_telling_the_caller_to_use_the_card_on_the_screen_exists_in_the_code() -> (
    None
):
    offenders = [
        f"{path.relative_to(SRC)}:{number}: {text.strip()[:120]}"
        for path in _source_files()
        for number, text in _string_literals(path)
        if _ON_SCREEN_LINE.search(text)
    ]
    assert not offenders, offenders


def test_tc046_the_old_wordings_are_absent_from_every_line_docstrings_and_comments_included() -> (
    None
):
    offenders = [
        f"{path.relative_to(SRC)}:{number}: {line.strip()}"
        for path in _source_files()
        for number, line in enumerate(path.read_text().splitlines(), start=1)
        if not line.lstrip().startswith("#") and _CARD_ON_SCREEN_LINE.search(line)
    ]
    assert not offenders, offenders


@pytest.mark.parametrize(
    "old",
    [
        "Tap Pay and book on the card on your screen.",
        "Please use the card on your screen to pay.",
        "Pay with the card on the screen, then come back.",
        "Your booking is held; use the card on your screen.",
        "Sorry, I didn't catch that. Say yes or no again, or tap Confirm on your screen.",
        "tap Confirm on your screen",
        "use the card on your screen",
        "on your screen",
        "tap Confirm",
        "the card on screen",
        "Press the button when you are ready.",
        "Look at your screen and say yes.",
        "You can see the card on your phone.",
    ],
)
def test_tc046_the_guard_would_catch_the_old_line(old: str) -> None:
    assert _ON_SCREEN_LINE.search(old), old


@pytest.mark.parametrize(
    "fine",
    [
        "I've sent it to your phone to approve.",
        "That approval is no longer open, so nothing has changed from here.",
        "The options are on their screen.",
        "Sorry, I didn't catch that. Say yes or no again.",
        "Sorry, I didn't catch that - please say yes to confirm, or no to cancel.",
        "A tap on a card that came on this channel.",
    ],
)
def test_tc046_the_guard_leaves_a_line_that_points_nowhere_alone(fine: str) -> None:
    assert not _ON_SCREEN_LINE.search(fine), fine


def test_tc046_the_literal_scan_reads_strings_and_skips_docstrings(tmp_path: Path) -> None:
    source = tmp_path / "lines.py"
    source.write_text(
        '"""A module that says tap Confirm on your screen in its docstring."""\n'
        "LINE = (\n"
        '    "Say yes or no again, "\n'
        '    "or tap Confirm on your screen."\n'
        ")\n"
        "\n\n"
        "def f() -> str:\n"
        '    """Tap the button."""\n'
        '    return f"press the button {1}"\n'
    )

    found = [text for _, text in _string_literals(source) if _ON_SCREEN_LINE.search(text)]

    assert found == [
        "Say yes or no again, or tap Confirm on your screen.",
        "press the button ",
    ]


# --- TC-044 / EC-005: not approved leaves the hold approvable -----------------------------------------


@pytest.mark.parametrize("reason", [None, "cancelled", "failed", "unknown"])
def test_tc044_a_not_approved_report_says_nothing_was_booked_and_the_hold_stays_open(
    reason: str | None,
) -> None:
    brain = _Brain()
    hold = brain.gate()
    brain.post({"message": "yes"})
    asked = len(brain.model.replies)

    events = brain.post({"a2ui_action": approval_report(hold, "not_approved", reason)})

    confirm = confirm_of(events)
    assert confirm["assistant_reply"] == not_approved_sentence(reason)
    assert "nothing was booked" in confirm["assistant_reply"]
    assert not claims_booking(confirm["assistant_reply"])
    assert confirm["hold_id"] == hold
    assert not actions_of(events)  # the app's own card asks again; no second card is drawn
    assert len(brain.model.replies) == asked
    assert brain.backend.calls.count("release_hold") == 0
    assert brain.backend.calls.count("confirm_hold") == 0
    assert brain.armed()

    # The hold can be approved again while it lives: a yes sends the request, for the same hold.
    again = brain.post({"message": "yes"})
    (request,) = approval_components(again)
    assert request["holdId"] == hold
    assert card_kinds(actions_of(again)) == [f"deleteSurface:approve-{hold}", "ApprovalRequest"]


def test_tc044_a_bank_decline_then_a_second_attempt_that_is_paid_books_once() -> None:
    from concierge.tools.prepaid import not_paid_retry_sentence

    brain = _Brain()
    hold = brain.gate()
    brain.post({"message": "yes"})

    declined = brain.post(
        {"a2ui_action": payment_report_from_approval(hold, "not_paid", reason="declined")}
    )
    assert confirm_of(declined)["assistant_reply"] == not_paid_retry_sentence("declined")
    assert brain.backend.calls.count("release_hold") == 0 and brain.armed()
    brain.post({"message": "yes"})  # approve again
    appointment = brain.backend.plant(BookingStatus.CONFIRMED)

    paid = brain.post(
        {"a2ui_action": payment_report_from_approval(hold, "paid", appointment_id=appointment)}
    )

    assert words(paid) == booked_sentence()
    assert brain.backend.calls.count("release_hold") == 1
    assert brain.backend.calls.count("confirm_hold") == 0
    assert not brain.armed()


# --- TC-033 / FR-042: booked only when the backend reads it confirmed -----------------------------------


def test_tc033_a_payment_that_reads_pending_is_not_booked_even_after_the_approval_request() -> None:
    brain = _Brain()
    hold = brain.gate()
    brain.post({"message": "yes"})
    appointment = brain.backend.plant(BookingStatus.PAYMENT_PENDING)
    before = brain.backend.calls.count("appointment_status")

    said = words(
        brain.post(
            {"a2ui_action": payment_report_from_approval(hold, "paid", appointment_id=appointment)}
        )
    )

    assert said == payment_pending_sentence()
    assert not claims_booking(said)
    assert brain.backend.calls.count("appointment_status") - before == 1


def test_tc033_an_approved_report_alone_is_never_a_booking() -> None:
    brain = _Brain()
    hold = brain.gate()
    brain.post({"message": "yes"})

    events = brain.post({"a2ui_action": approval_report(hold, "approved")})

    assert words(events) == "" and not actions_of(events) and "confirm" not in kinds(events)
    assert kinds(events)[-1] == "done"
    assert brain.backend.calls.count("confirm_hold") == 0
    assert brain.backend.calls.count("release_hold") == 0
    assert brain.backend.calls.count("appointment_status") == 0
    assert brain.armed()  # still open: the payment report decides


# --- reports that match no open request resume nothing ------------------------------------------------


def _bad_surface(body: dict[str, Any]) -> None:
    body["action"]["surfaceId"] = "confirm-nope"


def _bad_component(body: dict[str, Any]) -> None:
    body["action"]["sourceComponentId"] = "other"


def _bad_outcome(body: dict[str, Any]) -> None:
    body["action"]["context"]["outcome"] = "maybe"


def _bad_reason(body: dict[str, Any]) -> None:
    body["action"]["context"]["reason"] = "because"


@pytest.mark.parametrize("break_it", [_bad_surface, _bad_component, _bad_outcome, _bad_reason])
def test_a_malformed_approval_report_resumes_nothing(break_it: Any) -> None:
    brain = _Brain()
    hold = brain.gate()
    brain.post({"message": "yes"})
    body = approval_report(hold)
    break_it(body)

    events = brain.post({"a2ui_action": body})

    assert words(events) == stale_approval_sentence()
    assert "confirm" not in kinds(events)
    assert brain.backend.calls.count("release_hold") == 0
    assert brain.armed()


def test_an_approval_report_for_another_hold_or_with_no_gate_resumes_nothing() -> None:
    brain = _Brain()
    brain.gate()

    other = brain.post({"a2ui_action": approval_report("hold_other")})
    assert words(other) == stale_approval_sentence() and brain.armed()

    none = _Brain()
    gone = none.post({"a2ui_action": approval_report("hold_gone")})
    assert words(gone) == stale_approval_sentence()
    assert none.backend.calls.count("release_hold") == 0


def test_inv004_junk_in_an_approval_report_never_reaches_the_record_or_the_graph() -> None:
    junk = {
        "card_number": "4242424242424242",
        "client_secret": "pi_3Abc_secret_zzz",
        "pin": "482913",
        "biometric": "face-ok",
    }
    brain = _Brain()
    hold = brain.gate()
    brain.post({"message": "yes"})

    events = brain.post({"a2ui_action": approval_report(hold, "not_approved", "failed", **junk)})

    assert confirm_of(events)["assistant_reply"] == not_approved_sentence("failed")
    state = brain.state()
    dumped = json.dumps(
        [getattr(m, "content", "") for m in state.values["messages"]], default=str
    ) + json.dumps(state.values["pending_confirmation"], default=str)
    for secret in junk.values():
        assert secret not in dumped
        assert secret not in json.dumps([d for _, d in events], default=str)


# --- the reader (the app -> brain contract) -----------------------------------------------------------


def _action(body: dict[str, Any]) -> Any:
    return read_renderer_message(body)


def test_the_reader_accepts_exactly_the_contract_and_keeps_three_fields() -> None:
    body = approval_report("h1", "not_approved", "cancelled", card_number="4242", pin="1")

    report_ = approval_report_for(_action(body))

    assert report_ == ApprovalReport(hold_id="h1", outcome="not_approved", reason="cancelled")
    assert report_.resume_value() == {
        "approval_report": {"hold_id": "h1", "outcome": "not_approved", "reason": "cancelled"}
    }
    assert reduced_approval_report(_action(body)) == {
        "name": "approval_report",
        "hold_id": "h1",
        "outcome": "not_approved",
        "reason": "cancelled",
    }
    assert is_approval_report_action(_action(body))
    assert approval_report_for(_action(approval_report("h1", "approved"))).outcome == "approved"


@pytest.mark.parametrize(
    "context",
    [
        {"hold_id": "", "outcome": "approved"},
        {"hold_id": "h1", "outcome": "paid"},
        {"hold_id": "h1", "outcome": "approved", "reason": "x"},
        {"hold_id": 3, "outcome": "approved"},
        {"outcome": "approved"},
    ],
)
def test_the_reader_refuses_anything_outside_the_contract(context: dict[str, Any]) -> None:
    assert approval_report_from(context) is None
    body = approval_report("h1")
    body["action"]["context"] = context
    assert approval_report_for(_action(body)) is None
    assert reduced_approval_report(_action(body)) == {"name": "approval_report"}


def test_the_reader_wants_the_requests_own_surface_and_root() -> None:
    assert approval_report_for(_action(approval_report("h1", surface="approve-h2"))) is None
    assert approval_report_for(_action(approval_report("h1", surface="confirm-h1"))) is None
    body = approval_report("h1")
    body["action"]["sourceComponentId"] = "btn"
    assert approval_report_for(_action(body)) is None


def test_a_resume_value_is_an_approval_report_only_under_its_key() -> None:
    value = ApprovalReport(hold_id="h1", outcome="not_approved").resume_value()
    assert approval_report_of(value) == ApprovalReport(hold_id="h1", outcome="not_approved")
    assert is_approval_report_shaped(value) and is_approval_report_shaped({"approval_report": 1})
    assert approval_report_of({"approval_report": {"hold_id": "h1", "outcome": "paid"}}) is None
    assert approval_report_of("yes") is None and not is_approval_report_shaped("yes")


def test_a_payment_report_may_come_from_the_approval_surface_or_the_confirm_surface() -> None:
    from_approval = payment_report_from_approval("h1", "not_paid", reason="declined")
    from_confirm = report("h1", "not_paid", "declined")

    assert payment_report_for(_action(from_approval)).hold_id == "h1"
    assert payment_report_for(_action(from_confirm)).hold_id == "h1"
    from_approval["action"]["surfaceId"] = "approve-h2"
    assert payment_report_for(_action(from_approval)) is None


def test_which_reports_leave_the_hold_open() -> None:
    from concierge.tools.prepaid import PaymentReport

    assert keeps_hold_open(ApprovalReport(hold_id="h", outcome="not_approved"))
    assert not keeps_hold_open(ApprovalReport(hold_id="h", outcome="approved"))
    for reason in (None, "cancelled", "declined", "could_not_start", "unknown"):
        assert keeps_hold_open(PaymentReport(hold_id="h", outcome="not_paid", reason=reason))
    for reason in ("window_lapsed", "slot_unavailable"):
        assert not keeps_hold_open(PaymentReport(hold_id="h", outcome="not_paid", reason=reason))
    assert not keeps_hold_open(PaymentReport(hold_id="h", outcome="paid"))


# --- free holds: the builder and the reader exist, a yes still commits (#275 switches it on) -----------


def _free_pending(**over: Any) -> dict[str, Any]:
    return {
        "hold_id": "h_free",
        "action": "create",
        "business_name": "Sharp and Co. Barbers",
        "service": "Men's Haircut",
        "start_at": "2026-07-20T15:00:00+10:00",
        "time_zone": "Australia/Brisbane",
        "prepayment": {"status": "none"},
        **over,
    }


def test_the_request_builder_makes_a_free_holds_request_with_zero_due_and_no_payment_card() -> None:
    facts = approval_facts(_free_pending())
    assert facts == {
        "hold_id": "h_free",
        "action": "create",
        "payment": "none",
        "service": "Men's Haircut",
        "venue": "Sharp and Co. Barbers",
        "start_at": "2026-07-20T15:00:00+10:00",
        "time_zone": "Australia/Brisbane",
        "amount_due": {"amount": 0},
    }

    message = approval_request(facts)

    assert checked(message, card="ApprovalRequest") is not None
    assert message[0]["createSurface"]["surfaceId"] == "approve-h_free"
    assert message[0]["createSurface"]["components"] == [
        {
            "id": "root",
            "component": "ApprovalRequest",
            "holdId": "h_free",
            "holdAction": "create",
            "payment": "none",
            "service": "Men's Haircut",
            "venueName": "Sharp and Co. Barbers",
            "startAt": "2026-07-20T15:00:00+10:00",
            "timeZone": "Australia/Brisbane",
            "amountDue": {"amount": 0},
        }
    ]


@pytest.mark.parametrize("action", ["cancel", "reschedule", "join_waitlist"])
def test_the_request_builder_never_makes_a_cancel_or_a_move_pay(action: str) -> None:
    facts = approval_facts(_free_pending(action=action, prepayment=None))
    assert facts["payment"] == "none" and facts["amount_due"] == {"amount": 0}
    assert "paymentCard" not in approval_request(facts)[0]["createSurface"]["components"][0]


def test_an_unreadable_quote_is_never_read_as_nothing_due() -> None:
    facts = approval_facts(_free_pending(prepayment={"status": "unknown"}))
    assert facts["payment"] == "unknown" and "amount_due" not in facts
    component = approval_request(facts)[0]["createSurface"]["components"][0]
    assert component["payment"] == "unknown" and "amountDue" not in component
    assert "paymentCard" not in component


def test_a_yes_to_a_free_hold_still_commits_and_sends_no_approval_request() -> None:
    brain = _Brain()
    brain.backend.quotes = [NONE]  # nothing due: a hold the caller simply confirms
    brain.post({"message": "book a Men's Haircut at 3pm"})

    events = brain.post({"message": "yes"})

    assert brain.backend.calls.count("confirm_hold") == 1
    assert not approval_components(events)
    assert not brain.armed()


def test_a_not_approved_report_for_a_free_hold_is_read_and_leaves_it_open() -> None:
    """The reader is built for #275: it works for a free hold, and it commits nothing."""
    brain = _Brain()
    brain.backend.quotes = [NONE]
    first = brain.post({"message": "book a Men's Haircut at 3pm"})
    hold = str(confirm_of(first)["hold_id"])

    events = brain.post({"a2ui_action": approval_report(hold, "not_approved")})

    assert confirm_of(events)["assistant_reply"] == not_approved_sentence(None)
    assert brain.backend.calls.count("confirm_hold") == 0
    assert brain.backend.calls.count("release_hold") == 0
    assert brain.armed()
