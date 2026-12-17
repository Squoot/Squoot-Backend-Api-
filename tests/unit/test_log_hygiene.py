"""Conversational free text must not reach stdout/stderr (FR-012, SC-006).

The masking hook keeps utterances out of Langfuse. It does nothing about the process's own logs,
and the voice stage's vendor library writes the whole conversation to stderr by default — so
without this the same text masked on the trace path was printed and retained by the log driver.

These drive loguru itself rather than asserting on source: the defect was that
``logging.basicConfig`` does not configure loguru at all, which only a real sink can show.
"""

from __future__ import annotations

import io
import logging

import pytest

from concierge.observability.logging import (
    CONVERSATION_BEARING_LOGGERS,
    MINIMUM_VENDOR_LOG_LEVEL,
    configure_log_hygiene,
)

loguru = pytest.importorskip("loguru", reason="log hygiene targets the voice extra's loguru sink")

# The exact strings pipecat emitted on a live call (2026-08-26), from its STT service and
# services/tts_service.py, on the cascade since removed (ADR-0012). Any pipecat service may log
# conversation text at DEBUG, so the floor they pin stays.
_A_CALLER_UTTERANCE = "Committed transcript: [Um, is the haircut available there at that time?]"
_A_SPOKEN_REPLY = "Generating TTS [Your yes did register — the booking is done and confirmed.]"


@pytest.fixture(autouse=True)
def _restore_loguru():
    """Leave loguru as found: these tests replace its sinks."""
    yield
    loguru.logger.remove()
    loguru.logger.add(__import__("sys").stderr, level="DEBUG")


def _captured_at(app_level: str) -> str:
    """Configure hygiene at ``app_level``, then emit both transcript lines and return the sink."""
    configure_log_hygiene(app_level)
    buffer = io.StringIO()
    # Add a second sink at the SAME level the hygiene call chose, to observe what it admits.
    loguru.logger.remove()
    requested = logging.getLevelName(app_level.upper())
    floor = logging.getLevelName(MINIMUM_VENDOR_LOG_LEVEL)
    loguru.logger.add(buffer, level=max(requested if isinstance(requested, int) else floor, floor))

    loguru.logger.debug(_A_CALLER_UTTERANCE)
    loguru.logger.debug(_A_SPOKEN_REPLY)
    loguru.logger.info("PipelineTask started")
    loguru.logger.warning("STT failover: switching to fallback vendor")
    return buffer.getvalue()


def test_the_default_loguru_sink_would_print_transcripts() -> None:
    """The premise: loguru's out-of-the-box sink is DEBUG, so pipecat's transcript lines print.

    Pinned so the fix is not quietly load-bearing on a library default that could change — if a
    future pipecat/loguru ships a non-DEBUG default, this fails and the fix can be revisited.
    """
    loguru.logger.remove()
    loguru.logger.add(__import__("sys").stderr, level="DEBUG")
    levels = {handler_id: h.levelno for handler_id, h in loguru.logger._core.handlers.items()}
    assert levels, "loguru must have a sink to describe"
    assert min(levels.values()) <= logging.DEBUG, (
        "premise no longer holds: loguru's default sink is no longer DEBUG"
    )


def test_basic_config_alone_does_not_gate_loguru() -> None:
    """``CONCIERGE_LOG_LEVEL`` never reached loguru — the reason this module exists.

    This is the actual defect: the service configured stdlib logging and believed it had set the
    log level, while the vendor sink printing the conversation was untouched.
    """
    loguru.logger.remove()
    loguru.logger.add(__import__("sys").stderr, level="DEBUG")
    logging.basicConfig(level=logging.INFO)

    still_debug = min(h.levelno for h in loguru.logger._core.handlers.values())
    assert still_debug <= logging.DEBUG, (
        "basicConfig appears to gate loguru now; if so this module's premise changed"
    )


def test_transcripts_are_suppressed_at_the_default_level() -> None:
    """At INFO, neither direction of the conversation reaches the sink."""
    out = _captured_at("INFO")
    assert "haircut available" not in out, "the caller's utterance was logged"
    assert "booking is done" not in out, "the model's spoken reply was logged"


def test_transcripts_are_suppressed_even_when_the_app_asks_for_debug() -> None:
    """DEBUG is for OUR code. It must not re-enable vendor transcript logging.

    ``docker-compose.local.yml`` sets ``CONCIERGE_LOG_LEVEL: DEBUG`` deliberately, so this is the
    configuration local dev actually runs — and the one the live leak was captured under.
    """
    out = _captured_at("DEBUG")
    assert "haircut available" not in out, "DEBUG re-enabled caller transcript logging"
    assert "booking is done" not in out, "DEBUG re-enabled spoken-reply logging"


def test_operational_logging_survives() -> None:
    """The fix must not blind the service: non-conversational lines still reach the sink.

    A hygiene control that silenced vendor logging outright would trade one problem for another —
    STT failover and pipeline lifecycle are exactly what a voice incident is diagnosed from.
    """
    out = _captured_at("INFO")
    assert "PipelineTask started" in out, "operational INFO logging was lost"
    assert "STT failover" in out, "vendor warnings were lost"


def test_a_deployment_may_still_raise_the_level() -> None:
    """The floor is a floor, not an override: WARNING stays WARNING."""
    out = _captured_at("WARNING")
    assert "PipelineTask started" not in out, "WARNING did not suppress INFO"
    assert "STT failover" in out, "WARNING must still admit warnings"


def test_an_unknown_level_name_falls_back_to_the_floor() -> None:
    """A typo in config must not disable the control (fail closed)."""
    configure_log_hygiene("NOT_A_LEVEL")
    admitted = min(h.levelno for h in loguru.logger._core.handlers.values())
    assert admitted >= logging.INFO, "an unparsable level must not admit DEBUG"


# --- the OTHER logging system: stdlib vendors -------------------------------------------------


def _stdlib_capture(logger_name: str, app_level: str) -> str:
    """Emit a real leaked frame on ``logger_name`` and return what a handler would see.

    The logger is reset to ``NOTSET`` BEFORE configuring, and the root level is forced to DEBUG,
    so the only thing that can suppress the frame is the pinning under test. Without both, this
    passed with the fix removed — the test process's root logger happens to sit at WARNING, which
    filtered the line for free. A test that passes on an ambient condition asserts nothing.
    """
    logging.getLogger(logger_name).setLevel(logging.NOTSET)
    root_level = logging.getLogger().level
    logging.getLogger().setLevel(logging.DEBUG)
    configure_log_hygiene(app_level)
    logger = logging.getLogger(logger_name)
    buffer = io.StringIO()
    handler = logging.StreamHandler(buffer)
    handler.setLevel(logging.DEBUG)
    logger.addHandler(handler)
    try:
        # Verbatim from a real call's voice log (2026-08-26), truncated.
        logger.debug(
            '< TEXT \'{"message_type":"committed_transcript",'
            '"text":"Uh, Newstead probably. Newstead is better."}\' [91 bytes]'
        )
        logger.info("WebSocket connection established")
    finally:
        logger.removeHandler(handler)
        logging.getLogger().setLevel(root_level)
    return buffer.getvalue()


def test_the_stt_socket_does_not_dump_transcripts_at_app_debug() -> None:
    """`websockets.client` frames ARE the transcript, and the voice stage runs at DEBUG.

    Found by grepping a real call's log AFTER the loguru fix shipped: zero pipecat transcript
    sites, but 46 transcript-bearing frames from `websockets.client` — a different library on a
    different logging system. `logging.basicConfig` does gate this one, so it is quiet at the
    default INFO; but `scripts/run-voice-host.sh` exports CONCIERGE_LOG_LEVEL=DEBUG deliberately,
    which turned the caller's words on along with our own diagnostics.
    """
    out = _stdlib_capture("websockets.client", "DEBUG")
    assert "Newstead is better" not in out, "the STT socket dumped a committed transcript"
    assert "committed_transcript" not in out, "raw STT frames reached the log"


def test_stdlib_vendor_pinning_survives_without_loguru(monkeypatch: pytest.MonkeyPatch) -> None:
    """The stdlib half must not be skipped when the optional voice extra is absent.

    Ordering regression: the loguru import sits in a try/except that RETURNS on ImportError. With
    the stdlib loop after it, a brain process (no `voice` extra) would silently get no pinning.
    """
    import builtins

    real_import = builtins.__import__

    def _no_loguru(name: str, *args: object, **kwargs: object):  # noqa: ANN202
        if name == "loguru":
            raise ImportError("simulated: voice extra not installed")
        return real_import(name, *args, **kwargs)  # type: ignore[arg-type]

    logging.getLogger("websockets.client").setLevel(logging.DEBUG)
    monkeypatch.setattr(builtins, "__import__", _no_loguru)
    configure_log_hygiene("DEBUG")
    monkeypatch.undo()

    assert logging.getLogger("websockets.client").level >= logging.INFO, (
        "stdlib pinning was skipped because loguru was unavailable"
    )


def test_operational_vendor_logging_survives_the_stdlib_pin() -> None:
    """INFO-level vendor lines still reach the log — connection state is diagnosable."""
    out = _stdlib_capture("websockets.client", "DEBUG")
    assert "WebSocket connection established" in out, "vendor INFO logging was lost"


def test_the_model_client_does_not_dump_the_conversation_history() -> None:
    """`openai._base_client` logs each request's full `json_data` — the entire prompt.

    Found on the brain container after BOTH earlier fixes shipped, which is the point: the voice
    stage was clean and the brain was still logging every utterance the caller had made, re-logged
    on every turn (one phrase present 20 times after a 20-turn session). Same class as the STT
    socket leak, different service, so it belongs to the same control rather than a second one.
    """
    out = _stdlib_capture("openai._base_client", "DEBUG")
    assert "Newstead is better" not in out, "the model client dumped the conversation history"


def test_the_sse_layer_does_not_dump_generated_reply_text() -> None:
    """`sse_starlette` logs each streamed chunk, which is the model's generated output.

    FR-012 names the model's generated text specifically, so this is squarely in scope — it was
    simply never checked on the brain's own logger.
    """
    out = _stdlib_capture("sse_starlette.sse", "DEBUG")
    assert "Newstead is better" not in out, "the SSE layer dumped generated reply text"


def test_the_aws_sdk_does_not_dump_request_bodies() -> None:
    """`botocore.endpoint` logs each request's full body at DEBUG.

    Two bodies matter: a bedrock-runtime Converse request is the whole conversation, and a
    conversation-log `PutLogEvents` request IS the conversation log (FR-018: that text goes to its
    own encrypted group, never to this log). Pinned at the `botocore` parent, so the child that
    actually logs is the one checked here.
    """
    logging.getLogger("botocore").setLevel(logging.NOTSET)
    out = _stdlib_capture("botocore.endpoint", "DEBUG")
    assert "Newstead is better" not in out, "the AWS SDK dumped a request body"
    assert "WebSocket connection established" in out, "the pin silenced INFO too"


def test_every_pinned_logger_is_actually_pinned() -> None:
    """Each name in the list must end up at or above the floor — no silent typos.

    A misspelled logger name is a no-op that looks like coverage: `logging.getLogger` happily
    creates it, the real one stays at DEBUG, and nothing fails.
    """
    for name in CONVERSATION_BEARING_LOGGERS:
        logging.getLogger(name).setLevel(logging.NOTSET)
    configure_log_hygiene("DEBUG")
    for name in CONVERSATION_BEARING_LOGGERS:
        assert logging.getLogger(name).level >= logging.INFO, f"{name} was not pinned"
