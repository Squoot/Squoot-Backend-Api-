"""No vendor-boundary handle reaches a caller at runtime (#158).

Incident (live eval 2026-10-07): the assistant said "Your booking reference is
h_b8f39a7322916f0d50d2c16c." The prompt rule and eval assertion from fc2940f cannot stop that;
these tests pin the runtime guard, through the real ``create_app`` + ``build_graph`` assembly.
"""

from __future__ import annotations

import base64
import json
import logging
from collections.abc import AsyncIterator
from typing import Any

import pytest
from fastapi.testclient import TestClient
from langchain_core.callbacks import AsyncCallbackManagerForLLMRun
from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import AIMessage, AIMessageChunk, BaseMessage
from langchain_core.outputs import ChatGeneration, ChatGenerationChunk, ChatResult
from langgraph.checkpoint.memory import InMemorySaver

from concierge.api import create_app
from concierge.api import handle_scrub as handle_scrub_module
from concierge.api.handle_scrub import HandleScrubber, scrub_payload
from concierge.brain.graph import build_graph
from concierge.tools.backend import StubBackend

HANDLE = "h_b8f39a7322916f0d50d2c16c"
SENTENCE = f"Your booking reference is {HANDLE}."


# --- HandleScrubber ------------------------------------------------------------------------


def _run(chunks: list[str]) -> tuple[str, HandleScrubber]:
    s = HandleScrubber()
    out = "".join(s.feed(c) for c in chunks) + s.flush()
    return out, s


@pytest.mark.parametrize("cut", range(len(SENTENCE) + 1))
def test_handle_split_at_every_position_is_scrubbed(cut: int) -> None:
    out, s = _run([SENTENCE[:cut], SENTENCE[cut:]])
    assert out == "Your booking reference is your booking."
    assert "h_" not in out
    assert s.count == 1


def test_lone_trailing_h_that_is_not_a_handle_is_emitted_unchanged() -> None:
    s = HandleScrubber()
    first = s.feed("Book it for tonigh")  # mid-word 'h' is never held
    held = s.feed(" the h")  # could start a handle: held back
    assert held == " the "
    rest = s.feed("air salon")
    assert first + held + rest + s.flush() == "Book it for tonigh the hair salon"
    assert s.count == 0


def test_flush_emits_held_text() -> None:
    s = HandleScrubber()
    assert s.feed("ends with h_") == "ends with "
    assert s.flush() == "h_"


def test_text_without_a_handle_is_byte_identical() -> None:
    text = "Sure - Men's Haircut at 3pm, $45. h_ is not one, nor is h_xyz or xh_abcdef0123456789."
    out, s = _run([text[:10], text[10:30], text[30:]])
    assert out == text
    assert s.count == 0


def test_two_handles_in_one_chunk() -> None:
    out, s = _run([f"{HANDLE} and h_00112233445566778899aabb done"])
    assert out == "your booking and your booking done"
    assert s.count == 2


def test_payload_prose_fields_are_scrubbed_and_ids_untouched() -> None:
    payload = {
        "hold_id": "hold_1",
        "summary": f"Booking {HANDLE} at 3pm",
        "assistant_reply": f"About {HANDLE}",
        "clarification_needed": "plain",
    }
    out = scrub_payload(payload, "t1")
    assert out["summary"] == "Booking your booking at 3pm"
    assert out["assistant_reply"] == "About your booking"
    assert out["clarification_needed"] == "plain"
    assert out["hold_id"] == "hold_1"
    assert HANDLE in payload["summary"]  # input not mutated


# --- Through the real app ------------------------------------------------------------------


class ChunkedModel(BaseChatModel):
    """Streams its reply as the given chunks, so a handle can straddle two of them."""

    chunks: list[str]

    @property
    def _llm_type(self) -> str:
        return "chunked-fake"

    def _generate(self, messages: list[BaseMessage], *a: Any, **k: Any) -> ChatResult:
        return ChatResult(
            generations=[ChatGeneration(message=AIMessage(content="".join(self.chunks)))]
        )

    async def _astream(
        self,
        messages: list[BaseMessage],
        stop: list[str] | None = None,
        run_manager: AsyncCallbackManagerForLLMRun | None = None,
        **kwargs: Any,
    ) -> AsyncIterator[ChatGenerationChunk]:
        for c in self.chunks:
            yield ChatGenerationChunk(message=AIMessageChunk(content=c))


def _jwt() -> str:
    def b64(d: dict) -> str:
        return base64.urlsafe_b64encode(json.dumps(d).encode()).decode().rstrip("=")

    return f"{b64({'alg': 'none', 'typ': 'JWT'})}.{b64({'sub': 'u1'})}.sig"


def _client(chunks: list[str]) -> TestClient:
    model = ChunkedModel(chunks=chunks)
    graph = build_graph(
        StubBackend(),
        checkpointer=InMemorySaver(),
        model_factory=lambda tier, tools: model,
    )
    return TestClient(create_app(graph=graph))


def _texts(client: TestClient) -> list[str]:
    out: list[str] = []
    headers = {"Authorization": f"Bearer {_jwt()}"}
    with client.stream(
        "POST", "/v1/chat", headers=headers, json={"session_id": "s1", "message": "ref?"}
    ) as resp:
        assert resp.status_code == 200
        event = None
        for line in resp.iter_lines():
            if line.startswith("event:"):
                event = line.split(":", 1)[1].strip()
            elif line.startswith("data:") and event == "token":
                out.append(json.loads(line.split(":", 1)[1])["text"])
    return out


SPLIT = ["Your booking reference is h_b8f39a73229", "16f0d50d2c16c."]


def test_a_handle_split_across_model_chunks_never_reaches_the_client(
    caplog: pytest.LogCaptureFixture,
) -> None:
    """Incident: "Your booking reference is h_b8f39a7322916f0d50d2c16c." (live eval 2026-10-07)."""
    with caplog.at_level(logging.WARNING, logger="concierge.api.handle_scrub"):
        spoken = "".join(_texts(_client(SPLIT)))

    assert "h_" not in spoken
    assert "is your booking." in spoken
    events = [r for r in caplog.records if r.getMessage() == "handle_scrubbed"]
    assert len(events) == 1
    assert events[0].count == 1  # type: ignore[attr-defined]
    assert "b8f39a73" not in caplog.text
    assert "reference is" not in caplog.text


def test_positive_control_the_handle_leaks_when_the_scrubber_is_disabled(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Proves the assertion above can fail: with the scrub made a no-op the handle arrives."""
    monkeypatch.setattr(handle_scrub_module, "scrub_text", lambda text: (text, 0))
    spoken = "".join(_texts(_client(SPLIT)))
    assert HANDLE in spoken


def test_a_clean_reply_passes_through_and_logs_nothing(caplog: pytest.LogCaptureFixture) -> None:
    with caplog.at_level(logging.WARNING, logger="concierge.api.handle_scrub"):
        spoken = "".join(_texts(_client(["All ", "good."])))
    assert spoken == "All good."
    assert not [r for r in caplog.records if r.getMessage() == "handle_scrubbed"]
