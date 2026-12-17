"""The first-turn greeting: "Hi <name>," then the answer, once per conversation.

Asked for 2026-08-21 ("there should be a welcome message ... when user start speaking and say hey
and name"), and deliberately NOT the connect-time greeting that was removed the day before. The
difference matters: a greeting spoken on connect plays into an empty room before the caller is
ready, which is why it was taken out. This one fires on the caller's FIRST PRESS and rides on the
same reply as their answer, so it costs no extra turn.

The name comes from the verified credential, never from the model and never from anything the
caller says. In practice it is usually absent — `squoot_be`'s client JWT carries uid/typ/roles/sid
and no name — so the nameless path here is the one that runs today, and it must read naturally
rather than like a missing variable.
"""

from __future__ import annotations

from types import SimpleNamespace

from concierge.api import (
    _greeting_text,
    _is_empty_opener,
    _is_new_conversation,
    _prepend_greeting,
)
from concierge.api.auth import principal_from_claims

# --- where the name comes from ------------------------------------------------------------------


def test_a_name_in_the_token_is_used() -> None:
    principal = principal_from_claims({"sub": "u1", "given_name": "Radik"}, "tok")
    assert principal.display_name == "Radik"


def test_only_the_first_word_of_a_full_name_is_used() -> None:
    """People are addressed by their given name, not their full legal one."""
    principal = principal_from_claims({"sub": "u1", "name": "Radik Mustafin"}, "tok")
    assert principal.display_name == "Radik"


def test_a_token_with_no_name_yields_none() -> None:
    """The normal case today — the real backend JWT carries no name claim at all."""
    assert principal_from_claims({"sub": "u1"}, "tok").display_name is None


def test_a_malformed_name_claim_is_ignored_rather_than_coerced() -> None:
    """Otherwise the concierge opens with "Hi None" or "Hi 12345"."""
    for junk in (12345, "", "   ", None, {"first": "Radik"}, []):
        claims = {"sub": "u1", "given_name": junk}
        assert principal_from_claims(claims, "tok").display_name is None, junk


def test_the_name_is_not_an_identity_or_permission_input() -> None:
    """Display only (INV-001/FR-011). Two callers sharing a name are still different people, and a
    name must never widen what someone may do.
    """
    a = principal_from_claims({"sub": "u1", "given_name": "Radik"}, "tok")
    b = principal_from_claims({"sub": "u2", "given_name": "Radik"}, "tok")
    assert a.user_id != b.user_id
    assert a.businesses == b.businesses == ()
    assert not a.is_member("biz_salon_1")


# --- what is actually spoken --------------------------------------------------------------------


def test_the_greeting_uses_the_name_when_there_is_one() -> None:
    assert _greeting_text("Radik") == "Hi Radik, "


def test_the_greeting_degrades_to_a_plain_hello_without_one() -> None:
    """The normal case today, so it must read naturally on its own — not leave a gap or say None."""
    assert _greeting_text(None) == "Hi, "


def test_the_greeting_joins_the_answer_as_one_utterance() -> None:
    """ "Hi Radik, tomorrow at one" is one spoken breath; a separate "Hi Radik." then a pause is
    two, and costs the caller a beat of silence for nothing.
    """
    assert _prepend_greeting("Hi Radik, ", "Tomorrow at one works.") == (
        "Hi Radik, Tomorrow at one works."
    )


def test_a_business_name_survives_the_join_intact() -> None:
    """The reason nothing is re-cased on the way through.

    An earlier version lower-cased the reply's first word so the sentence read more naturally —
    and turned "Sharp & Co." into "sharp & Co.", which TTS says as the adjective. A business name
    is the one word the caller most needs to hear correctly, and no rule can reliably tell
    "Sharp" (a name) from "Tomorrow" (not one), so nothing is touched.
    """
    assert _prepend_greeting("Hi, ", "QuickClips can take you at one.") == (
        "Hi, QuickClips can take you at one."
    )
    assert _prepend_greeting("Hi, ", "Sharp & Co. have nothing today.") == (
        "Hi, Sharp & Co. have nothing today."
    )


def test_joining_handles_a_one_word_reply() -> None:
    """A terse reply is still a valid one — no trailing space, no crash."""
    assert _prepend_greeting("Hi, ", "Yes.") == "Hi, Yes."


# --- when it fires ------------------------------------------------------------------------------


def _state(messages: list | None) -> SimpleNamespace:
    return SimpleNamespace(values={"messages": messages} if messages is not None else {})


def test_a_thread_with_no_history_is_a_new_conversation() -> None:
    assert _is_new_conversation(_state([]))
    assert _is_new_conversation(_state(None))


def test_a_thread_with_history_is_not() -> None:
    """The caller is greeted once per conversation, not once per turn."""
    assert not _is_new_conversation(_state(["something was already said"]))


def test_a_missing_checkpoint_counts_as_new() -> None:
    """Nothing has been said on this thread, so a greeting is correct — and the alternative (never
    greeting when state is unreadable) fails silently.
    """
    assert _is_new_conversation(SimpleNamespace(values=None))


def test_a_model_written_greeting_is_stripped_so_the_caller_hears_only_one() -> None:
    """The system already prepends "Hi, ", so a greeting the model writes lands SECOND: a real
    2026-08-24 call opened "Hi, Hello! How can I help you today?". The voice register forbids it,
    but a prompt rule can be talked out of and this filter cannot."""
    for opener in (
        "Hello!",
        "Hi there!",
        "How can I help you today?",
        "Good morning.",
        "Thanks for calling.",
    ):
        assert _is_empty_opener(opener), f"{opener!r} should be stripped"


def test_a_greeting_that_carries_the_answer_survives() -> None:
    """The whole point of the length bound: cutting "Hello." must not cut a sentence that merely
    STARTS with a greeting and then answers the question."""
    for kept in (
        "Hello, Sharp and Co. can do Thursday at ten.",
        "How can I help you find a barber near Newstead today?",
    ):
        assert not _is_empty_opener(kept), f"{kept!r} should survive"


# ---------------------------------------------------------------------------------------------
# Where the name comes from.
#
# It used to come from `CONCIERGE_DEV_CALLER_NAME`, local scaffolding that stood in for a JWT
# claim squoot_be does not send. That greeted EVERY caller by whatever name sat in an env var —
# the same name for all of them, and not theirs. The profile is the real source, and these tests
# pin that: the name on the caller's own row, or no name at all.
# ---------------------------------------------------------------------------------------------


async def test_the_name_comes_from_the_callers_profile_when_the_token_has_none() -> None:
    """squoot_be's access token carries sub/uid/roles/sid and no name, so the profile is the only
    place the greeting can come from against a real backend."""
    from concierge.tools.backend import StubBackend
    from concierge.tools.principal import Principal

    backend = StubBackend()
    named = Principal(user_id="u_1", display_name="Brian Tester")

    assert await backend.caller_given_name(named) == "Brian"


async def test_only_the_given_name_is_used() -> None:
    """ "Brian Tester" is addressed as "Brian" — a concierge uses the name people answer to."""
    from concierge.tools.backend import StubBackend
    from concierge.tools.principal import Principal

    backend = StubBackend()
    assert await backend.caller_given_name(Principal(user_id="u", display_name="Brian Tester")) == (
        "Brian"
    )


async def test_a_caller_with_no_name_is_greeted_without_one() -> None:
    """No name on the profile is an ordinary state, not a failure: the greeting simply drops it.

    This is the path that must never raise — a nameless hello is a slightly plainer call, while an
    exception here would fail the session over a courtesy.
    """
    from concierge.tools.backend import StubBackend
    from concierge.tools.principal import Principal

    backend = StubBackend()
    assert await backend.caller_given_name(Principal(user_id="u_2")) is None
    assert _greeting_text(None) == "Hi, "


# ---------------------------------------------------------------------------------------------
# One greeting, whoever says it.
#
# On the realtime path the voice stage greets for itself — the agent's own reply, or its opening
# ack. On 2026-10-09 the caller heard "Hi Ann — sure, I'm on it." and then the brain's answer,
# "Hi Ann, One option came up…". The voice stage now says it greeted (`X-Voice-Greeted`) and
# the brain leaves its hello off. Driven through the real app, so the header has to survive the
# route, the turn and the stream to matter.
# ---------------------------------------------------------------------------------------------

_ANSWER = "One option came up at Old Town Barbers."


def _first_voice_reply(**headers: str) -> str:
    """The spoken text of the first voice turn of a new conversation, for a caller named Ann."""
    import base64
    import json

    from fastapi.testclient import TestClient
    from langchain_core.messages import AIMessage
    from langgraph.checkpoint.memory import InMemorySaver

    from concierge.api import create_app
    from concierge.brain.graph import build_graph
    from concierge.tools.backend import StubBackend

    from .test_api import _events
    from .test_conversation_log_agents import StreamingScriptedModel

    def b64(d: dict) -> str:
        return base64.urlsafe_b64encode(json.dumps(d).encode()).decode().rstrip("=")

    token = f"{b64({'alg': 'none', 'typ': 'JWT'})}.{b64({'sub': 'u1', 'given_name': 'Ann'})}.sig"
    model = StreamingScriptedModel(replies=[AIMessage(content=_ANSWER)])
    graph = build_graph(
        StubBackend(), checkpointer=InMemorySaver(), model_factory=lambda tier, tools: model
    )
    events = _events(
        TestClient(create_app(graph=graph)),
        {"Authorization": f"Bearer {token}", "X-Modality": "voice", **headers},
        {"session_id": "s-greet", "message": "I'd like a haircut in London, UK"},
    )
    return "".join(data["text"] for event, data in events if event == "token")


def test_the_first_voice_turn_is_greeted_by_the_brain() -> None:
    """A voice caller that does not say it greeted (the removed cascade never did) gets the
    brain's hello: nothing else greets there."""
    assert _first_voice_reply() == f"Hi Ann, {_ANSWER}"


def test_a_voice_stage_that_already_greeted_gets_no_second_hello() -> None:
    assert _first_voice_reply(**{"X-Voice-Greeted": "true"}) == _ANSWER


def test_only_true_suppresses_the_greeting() -> None:
    """Read like every boolean header (any case, trimmed): anything but ``true`` leaves the
    greeting where it was."""
    assert _first_voice_reply(**{"X-Voice-Greeted": " TRUE "}) == _ANSWER
    for value in ("yes", "1", "false", ""):
        assert _first_voice_reply(**{"X-Voice-Greeted": value}) == f"Hi Ann, {_ANSWER}", value
