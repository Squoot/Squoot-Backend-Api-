"""``rtvi.py`` — the realtime pipeline's RTVI surface: credential refresh, and the gate's question.

Covers TC-008 (voice never classifies confirm/decline) and INV-001 (transport only, never the
brain) by inspection, the gate's spoken question as :func:`gate_question_text` reads it out of the
brain's ``confirm`` payload, and :class:`CredentialRefreshProcessor` driven through Pipecat's own
``run_test`` harness.

The RTVI action cards, the tapped-confirm gate resume and the cascade's spoken yes/no ask went with
the STT/TTS cascade (ADR-0012), removed on 2026-10-12; the realtime pipeline never carried them.
"""

from __future__ import annotations

import inspect
from typing import Any

import pytest
from pipecat.processors.frameworks.rtvi.frames import RTVIClientMessageFrame
from pipecat.tests.utils import run_test

from concierge.transport.rtvi import (
    CredentialRefreshProcessor,
    gate_question_states_action,
    gate_question_text,
)

CONFIRM_PAYLOAD = {
    "type": "confirm_booking",
    "hold_id": "hold_1",
    "action": "book",
    "summary": "a haircut with Geoffrey, Friday 2 pm",
    "expires_at": "2026-07-30T12:05:00Z",
}

# --- the gate's question ------------------------------------------------------------------------


def test_the_realtime_question_carries_no_ask() -> None:
    """2026-10-09: on the realtime path the ask made a long question longer, and a caller's "yes"
    over it was taken for a barge-in on a question they had heard. The realtime path speaks the
    question alone."""
    question = {**CONFIRM_PAYLOAD, "summary": "Shall I book you in for a Trim at Cutters?"}

    assert gate_question_text(question) == "Shall I book you in for a Trim at Cutters?"
    assert gate_question_states_action(question)
    reask = {**question, "assistant_reply": "Sorry, was that a yes?"}
    assert gate_question_text(reask) == "Sorry, was that a yes?"
    assert not gate_question_states_action(reask)
    assert gate_question_text({"hold_id": "hold_1"}) == ""
    assert not gate_question_states_action({"hold_id": "hold_1"})


def test_the_question_prefers_the_clarification_on_a_re_ask() -> None:
    """A re-ask must speak WHY, not repeat the card text (2026-08-21 regression).

    The brain adds ``assistant_reply`` only when an answer was not understood. Speaking the raw
    ``summary`` again instead is what made the loop feel unbreakable: the caller heard the identical
    "Book Men's Haircut with Any stylist on Saturday 22 August at 2:00 PM" three times with no hint
    that anything had gone wrong.
    """
    payload = {**CONFIRM_PAYLOAD, "assistant_reply": "I didn't catch that — was that a yes?"}
    assert gate_question_text(payload) == "I didn't catch that — was that a yes?"


def test_the_question_falls_back_to_the_summary_when_the_clarification_is_blank() -> None:
    """An empty or whitespace reply must not silence the gate — the summary still gets spoken, and
    it states the action."""
    payload = {**CONFIRM_PAYLOAD, "assistant_reply": "   "}
    assert gate_question_text(payload) == "a haircut with Geoffrey, Friday 2 pm"
    assert gate_question_states_action(payload)


def test_the_question_is_never_asked_without_stating_the_action() -> None:
    """Prompting for a yes/no with no action stated would invite confirming something unheard."""
    assert gate_question_text({"summary": "   "}) == ""
    assert not gate_question_states_action({"summary": "   "})


def test_a_real_summary_is_spoken_exactly_as_the_backend_wrote_it() -> None:
    """The string production emits since the 2026-08-25 rewrite: a question, with its own "?". The
    realtime question adds nothing to it — no ask, and no second terminator (the "?." heard on the
    2026-08-26 call)."""
    summary = (
        "Shall I book you in for a Men's Haircut with Marcus at Sharp and Co. Barbers on Saturday "
        "the twenty-ninth at nine in the morning, sixty-five Australian dollars?"
    )
    assert gate_question_text({"summary": f"{summary}  "}) == summary


# --- FR-008 / INV-001 (by inspection, scoped to this module) -------------------------------------


def test_rtvi_code_never_classifies_confirm_or_decline() -> None:
    """No affirmative/negative keyword matching or confirm heuristic in this module's actual code —
    the hard boundary. Scoped to the code's bodies (like ``test_gate.py``'s own equivalent checks),
    not the module's prose *about* the boundary, which legitimately names what it does NOT do.
    """
    for code in (CredentialRefreshProcessor, gate_question_text, gate_question_states_action):
        lowered = inspect.getsource(code).lower()
        for banned in ("classify_confirm", "is_affirmative", "is_confirmation", '== "yes"'):
            assert banned not in lowered, f"banned confirm classification in {code.__name__}"


def test_rtvi_module_never_imports_the_brain() -> None:
    """INV-001: transport is transport-only — no executable import of ``concierge.brain`` in this
    module. Checked against the actual import statements, not the docstrings that reference
    ``brain/graph.py`` by name to explain what this module deliberately does not duplicate.
    """
    import ast

    import concierge.transport.rtvi as rtvi_module

    tree = ast.parse(inspect.getsource(rtvi_module))
    imported_modules = [
        alias.name
        for node in ast.walk(tree)
        if isinstance(node, ast.Import)
        for alias in node.names
    ] + [node.module for node in ast.walk(tree) if isinstance(node, ast.ImportFrom) and node.module]

    assert imported_modules, "parsed no imports at all: the check below would pass vacuously"
    assert not any(
        m == "concierge.brain" or m.startswith("concierge.brain.") for m in imported_modules
    )


# --- CredentialRefreshProcessor: the realtime pipeline's refresh stage (2026-10-02) --------------


async def test_a_refresh_is_applied_with_its_posix_expiry_rebased_and_then_consumed() -> None:
    from concierge.transport.credentials import SessionCredential, VoiceCredentialBinding

    monotonic = [500.0]
    binding = VoiceCredentialBinding(
        SessionCredential(token="tok-1", subject="user-1", expires_at=510.0),
        clock=lambda: monotonic[0],
    )
    processor = CredentialRefreshProcessor(
        binding, session_id="s1", wall_clock=lambda: 1_790_000_000.0
    )
    refresh = RTVIClientMessageFrame(
        msg_id="r1",
        type="credential_refresh",
        data={"token": "tok-2", "subject": "user-1", "expires_at": 1_790_000_600},
    )

    down, _ = await run_test(processor, frames_to_send=[refresh], expected_down_frames=[])

    assert down == []
    assert binding.bearer_token() == "tok-2"
    monotonic[0] += 600.0  # exactly the lifetime the app sent
    assert binding.expired


@pytest.mark.parametrize(
    "data",
    [
        None,
        {"token": "tok-2", "subject": "user-1"},
        {"token": "tok-2", "subject": "user-1", "expires_at": "soon"},
        {"token": "", "subject": "user-1", "expires_at": 1_790_000_600},
        {"token": "tok-2", "subject": "user-1", "expires_at": True},
    ],
)
async def test_a_malformed_refresh_is_dropped_and_the_credential_kept(data: Any) -> None:
    from ._helpers import binding_for_tests

    binding = binding_for_tests("tok-1")
    processor = CredentialRefreshProcessor(binding, session_id="s1")
    refresh = RTVIClientMessageFrame(msg_id="r1", type="credential_refresh", data=data)

    down, _ = await run_test(processor, frames_to_send=[refresh], expected_down_frames=[])

    assert down == []
    assert binding.bearer_token() == "tok-1"


async def test_the_refresh_stage_passes_other_client_messages_through_unchanged() -> None:
    from ._helpers import binding_for_tests

    processor = CredentialRefreshProcessor(binding_for_tests("tok-1"), session_id="s1")
    frames = [
        RTVIClientMessageFrame(msg_id="m1", type="push_to_talk_start", data=None),
        RTVIClientMessageFrame(msg_id="m2", type="tapped", data={"confirmed": True}),
    ]

    down, _ = await run_test(
        processor,
        frames_to_send=frames,
        expected_down_frames=[RTVIClientMessageFrame, RTVIClientMessageFrame],
    )

    assert down == frames
