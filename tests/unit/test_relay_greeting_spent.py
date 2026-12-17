"""#270: the greeting is spent the moment a turn speaks anything, never later than that.

The hello rides on the reply's first words. A turn can speak without reply text: the readback of a
hold it ends on, or a wait line its timer put out. Giving the greeting back after those let the
call's next turn say "Hi Ann," in the middle of the conversation. It goes back only when the turn
spoke nothing at all.
"""

from __future__ import annotations

import base64
import json
from typing import Any

from fastapi.testclient import TestClient
from langchain_core.messages import AIMessage
from langgraph.checkpoint.memory import InMemorySaver

from concierge.api import create_app
from concierge.brain.graph import build_graph
from concierge.tools.backend import StubBackend
from tests.unit.test_api import HOLD_CALL, NOW, _events
from tests.unit.test_relay_turns import (
    _committed,
    _confirm,
    _spoken,
    _streaming_client,
    greetings,  # noqa: F401
)
from tests.unit.test_voice_wait_lines import FakeClock, _app, _says


def _headers(call_id: str = "call-1") -> dict[str, str]:
    def b64(d: dict) -> str:
        return base64.urlsafe_b64encode(json.dumps(d).encode()).decode().rstrip("=")

    token = f"{b64({'alg': 'none', 'typ': 'JWT'})}.{b64({'sub': 'u1', 'given_name': 'Ann'})}.sig"
    return {"Authorization": f"Bearer {token}", "X-Modality": "voice", "X-Call-Id": call_id}


def test_a_first_turn_that_ends_on_a_confirm_question_spends_the_greeting(greetings: Any) -> None:  # noqa: F811
    """The readback is spoken by the voice stage from the ``confirm`` event, so the turn spoke."""
    from tests.unit.test_conversation_log_agents import StreamingScriptedModel

    model = StreamingScriptedModel(
        replies=[
            AIMessage(content="", tool_calls=[HOLD_CALL]),
            AIMessage(content="Booked. Anything else?"),
            AIMessage(content="You are welcome."),
        ]
    )
    backend = StubBackend(now=NOW)
    graph = build_graph(
        backend, checkpointer=InMemorySaver(), model_factory=lambda tier, tools: model
    )
    client = TestClient(create_app(graph=graph, backend=backend))

    def say(words: str) -> list[tuple[str, dict]]:
        return _events(client, _headers(), {"session_id": "s", "message": words})

    first = say("book a Men's Haircut at 3pm")
    assert _confirm(first), "the turn ended on the readback"
    assert _spoken(first) == "", "no reply text: the readback is all the caller heard"
    answered = say("yes, book it")
    later = say("thanks")

    assert _committed(answered)
    assert _spoken(answered) and _spoken(later), "the later turns spoke, so a hello would show"
    assert "Hi Ann" not in _spoken(answered) + _spoken(later), "a hello in the middle of the call"


def test_a_turn_that_spoke_only_a_wait_line_spends_the_greeting(greetings: Any) -> None:  # noqa: F811
    clock = FakeClock()
    client, _, _ = _app(
        clock, [AIMessage(content=""), AIMessage(content="One option came up.")], 4.0
    )

    silent = _events(client, _headers(), {"session_id": "s", "message": "hello"})
    assert _says(silent), "the wait line went out"
    assert _spoken(silent) == ""
    answered = _events(client, _headers(), {"session_id": "s", "message": "hello?"})

    assert "Hi Ann" not in _spoken(answered)


def test_a_turn_that_spoke_nothing_at_all_gives_the_greeting_back(greetings: Any) -> None:  # noqa: F811
    client = _streaming_client("", "One option came up.")

    silent = _events(client, _headers(), {"session_id": "s", "message": "hello"})
    assert _spoken(silent) == ""
    answered = _events(client, _headers(), {"session_id": "s", "message": "hello?"})

    assert _spoken(answered) == "Hi Ann, One option came up."
