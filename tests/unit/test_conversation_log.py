"""The conversation log's writer, its records, and its configuration
(``concierge-pii-egress-controls`` FR-014…FR-020, amended 2026-10-07).

The writer is driven against a fake CloudWatch Logs client that behaves like the real one where it
matters here: ``CreateLogStream`` answers "already exists" for a stream it has, ``PutLogEvents``
can be told to fail with a real-shaped AWS error code, and nothing touches the network. One test
builds the real boto3 client, so the dependency and its configuration are exercised too.

The voice and brain hooks are in ``test_conversation_log_voice.py`` and
``test_conversation_log_agents.py``.
"""

from __future__ import annotations

import json
import logging
import threading
import time
from datetime import UTC, date, datetime
from typing import Any

import pytest

import concierge.observability.conversation_log as conversation_log_module
from concierge.config import Settings, get_settings
from concierge.observability.conversation_log import (
    MAX_EVENT_BYTES,
    TRUNCATION_MARKER,
    CloudWatchConversationLog,
    ConversationRecorder,
    NullConversationLog,
    cloudwatch_logs_client,
    configure_conversation_log,
    conversation_log,
    encode_event,
    shutdown_conversation_log,
    stream_name,
)
from tests.unit._helpers import RecordingConversationLog

GROUP = "/squoot-dev/concierge/conversations"
SECRET_WORDS = "my door code is 4471 and I live at 9 Wattle Street"


class _AwsError(Exception):
    """Shaped like botocore's ``ClientError``: the code lives in ``response["Error"]["Code"]``."""

    def __init__(self, code: str) -> None:
        super().__init__(f"An error occurred ({code}) when calling the operation")
        self.response = {"Error": {"Code": code, "Message": "details"}}


class FakeLogsClient:
    def __init__(
        self,
        *,
        existing_streams: tuple[str, ...] = (),
        put_errors: list[Exception] | None = None,
        create_errors: list[Exception] | None = None,
        rejected: dict[str, int] | None = None,
        deny_everything: bool = False,
    ) -> None:
        self.streams = set(existing_streams)
        self.created: list[str] = []
        self.puts: list[dict[str, Any]] = []
        self.put_errors = list(put_errors or [])
        self.create_errors = list(create_errors or [])
        self.rejected = rejected
        self.deny_everything = deny_everything
        self.attempts = 0
        """Every call made to the destination, refused or not."""

    def create_log_stream(self, *, logGroupName: str, logStreamName: str) -> None:  # noqa: N803
        assert logGroupName == GROUP
        self.attempts += 1
        if self.deny_everything:
            raise _AwsError("AccessDeniedException")
        if self.create_errors:
            raise self.create_errors.pop(0)
        if logStreamName in self.streams:
            raise _AwsError("ResourceAlreadyExistsException")
        self.streams.add(logStreamName)
        self.created.append(logStreamName)

    def put_log_events(
        self,
        *,
        logGroupName: str,  # noqa: N803
        logStreamName: str,  # noqa: N803
        logEvents: list[dict[str, Any]],  # noqa: N803
    ) -> dict[str, Any]:
        assert logGroupName == GROUP
        self.attempts += 1
        if self.deny_everything:
            raise _AwsError("AccessDeniedException")
        if self.put_errors:
            raise self.put_errors.pop(0)
        self.puts.append({"stream": logStreamName, "events": list(logEvents)})
        return {"rejectedLogEventsInfo": self.rejected} if self.rejected else {}

    def sent(self, stream: str | None = None) -> list[dict[str, Any]]:
        return [
            json.loads(event["message"])
            for put in self.puts
            if stream is None or put["stream"] == stream
            for event in put["events"]
        ]


def _log(client: FakeLogsClient, **kwargs: Any) -> CloudWatchConversationLog:
    kwargs.setdefault("flush_interval_seconds", 60.0)
    return CloudWatchConversationLog(GROUP, client_factory=lambda: client, **kwargs)


def _record(n: int, text: str = "hello") -> dict[str, Any]:
    return {"v": 1, "event": "user_turn", "session_id": "s1", "text": f"{text} {n}"}


def _wait_until(predicate: Any, *, seconds: float = 3.0) -> None:
    deadline = time.monotonic() + seconds
    while not predicate():
        if time.monotonic() > deadline:
            raise AssertionError("condition never became true")
        time.sleep(0.01)


@pytest.fixture(autouse=True)
def _fresh_settings_and_log() -> Any:
    get_settings.cache_clear()
    yield
    get_settings.cache_clear()
    shutdown_conversation_log(timeout_seconds=1.0)


# --- batching and sending -----------------------------------------------------------------------


def test_records_are_sent_per_stream_in_timestamp_order() -> None:
    client = FakeLogsClient()
    log = _log(client)

    log.write("voice/2026-10-07/s1", _record(3), timestamp_ms=3_000)
    log.write("voice/2026-10-07/s1", _record(1), timestamp_ms=1_000)
    log.write("agents/2026-10-07/s1", _record(9), timestamp_ms=9_000)
    log.write("voice/2026-10-07/s1", _record(2), timestamp_ms=2_000)
    log.close()

    assert sorted(client.created) == ["agents/2026-10-07/s1", "voice/2026-10-07/s1"]
    voice = [put for put in client.puts if put["stream"] == "voice/2026-10-07/s1"]
    assert len(voice) == 1, "one stream's records go out as one batch"
    assert [e["timestamp"] for e in voice[0]["events"]] == [1_000, 2_000, 3_000]
    assert [r["text"] for r in client.sent("voice/2026-10-07/s1")] == [
        "hello 1",
        "hello 2",
        "hello 3",
    ]
    assert log.dropped == 0


def test_a_full_batch_goes_out_without_waiting_for_the_interval() -> None:
    client = FakeLogsClient()
    log = _log(client, max_batch_events=2)

    for n in range(5):
        log.write("s", _record(n), timestamp_ms=n)
    log.close()

    assert [len(put["events"]) for put in client.puts] == [2, 2, 1]


def test_a_batch_never_exceeds_the_byte_limit() -> None:
    client = FakeLogsClient()
    one = len(json.dumps(_record(0), separators=(",", ":")).encode()) + 26
    log = _log(client, max_batch_bytes=one * 2)

    for n in range(3):
        log.write("s", _record(n), timestamp_ms=n)
    log.close()

    assert [len(put["events"]) for put in client.puts] == [2, 1]


def test_a_partial_batch_goes_out_when_the_interval_elapses() -> None:
    client = FakeLogsClient()
    log = _log(client, flush_interval_seconds=0.05)

    log.write("s", _record(1), timestamp_ms=1)
    _wait_until(lambda: client.puts)

    assert client.sent() == [_record(1)]
    log.close()


def test_flush_sends_one_streams_records_now_and_leaves_the_rest() -> None:
    client = FakeLogsClient()
    log = _log(client)

    log.write("voice/a", _record(1), timestamp_ms=1)
    log.write("voice/b", _record(2), timestamp_ms=2)
    log.flush("voice/a", timeout_seconds=3.0)

    assert [put["stream"] for put in client.puts] == ["voice/a"]
    log.close()
    assert [put["stream"] for put in client.puts] == ["voice/a", "voice/b"]


def test_a_stream_that_already_exists_is_used_not_counted_as_an_error() -> None:
    client = FakeLogsClient(existing_streams=("s",))
    log = _log(client)

    log.write("s", _record(1), timestamp_ms=1)
    log.close()

    assert client.sent("s") == [_record(1)]
    assert log.dropped == 0


def test_a_stream_that_vanished_is_made_again_and_the_batch_retried_once() -> None:
    client = FakeLogsClient(put_errors=[_AwsError("ResourceNotFoundException")])
    log = _log(client)

    log.write("s", _record(1), timestamp_ms=1)
    log.close()

    assert client.sent("s") == [_record(1)]
    assert log.dropped == 0


def test_the_writer_only_ever_creates_streams_and_puts_events() -> None:
    """The task role is granted CreateLogStream/PutLogEvents/DescribeLogStreams on the group and
    nothing else: the writer must never try to create the group or set its retention."""
    asked_for: list[str] = []

    class _OnlyWhatIsGranted(FakeLogsClient):
        def __getattr__(self, name: str) -> Any:  # reached only for what the fake does not have
            asked_for.append(name)
            raise AttributeError(name)

    client = _OnlyWhatIsGranted()
    log = _log(client)
    log.write("s", _record(1), timestamp_ms=1)
    log.close()

    assert asked_for == []
    assert client.created == ["s"] and client.sent() == [_record(1)]
    assert log.dropped == 0


# --- best-effort: drop and count, never raise, never log text (FR-017) ---------------------------


def test_an_aws_error_drops_and_counts_the_batch_and_logs_no_text(
    caplog: pytest.LogCaptureFixture,
) -> None:
    client = FakeLogsClient(put_errors=[_AwsError("ServiceUnavailableException")])
    log = _log(client)

    with caplog.at_level(logging.DEBUG):
        for n in range(3):
            log.write("voice/2026-10-07/s1", _record(n, SECRET_WORDS), timestamp_ms=n)
        log.flush(timeout_seconds=3.0)
        # The next batch is unaffected by the failed one.
        log.write("voice/2026-10-07/s1", _record(9), timestamp_ms=9)
        log.close()

    assert log.dropped == 3
    assert client.sent() == [_record(9)]
    warnings = [r.getMessage() for r in caplog.records if r.levelno >= logging.WARNING]
    assert any("dropped 3 record(s)" in m and "ServiceUnavailableException" in m for m in warnings)
    assert all(SECRET_WORDS not in r.getMessage() for r in caplog.records)
    assert all("4471" not in r.getMessage() for r in caplog.records)


def _warnings_from_the_log(caplog: pytest.LogCaptureFixture) -> list[str]:
    return [
        r.getMessage()
        for r in caplog.records
        if r.name == conversation_log_module.__name__ and r.levelno >= logging.WARNING
    ]


@pytest.mark.parametrize("refused_at", ["put", "create"])
def test_access_denied_stops_the_writer_for_the_process(
    caplog: pytest.LogCaptureFixture, refused_at: str
) -> None:
    """squoot_IaC's kill switch removes the task role's write grants while a running task keeps
    its configured group: the first AccessDenied stops writing for the process — one warning with
    a count and no text, no further attempt on the destination, everything after it dropped — and
    the log reports itself off, so recorders stop building records."""
    denied = _AwsError("AccessDeniedException")
    client = (
        FakeLogsClient(put_errors=[denied])
        if refused_at == "put"
        else FakeLogsClient(create_errors=[denied])
    )
    log = _log(client)
    recorder = ConversationRecorder(log, service="voice", channel="voice", session_id="s1")

    with caplog.at_level(logging.DEBUG):
        for n in range(3):
            log.write("s", _record(n, SECRET_WORDS), timestamp_ms=n)
        log.flush(timeout_seconds=3.0)
        attempts_when_refused = client.attempts
        assert not log.enabled and not recorder.enabled

        # The process carries on: later writes and flushes contact nothing and raise nothing.
        for n in range(3, 8):
            log.write("s", _record(n, SECRET_WORDS), timestamp_ms=n)
        recorder.user_turn(SECRET_WORDS)
        recorder.session_end()
        log.flush(timeout_seconds=1.0)
        log.close()

    assert client.attempts == attempts_when_refused, "no attempt after the first refusal"
    assert client.puts == []
    assert log.dropped == 8
    [warning] = _warnings_from_the_log(caplog)
    assert "stopped for this process" in warning and "AccessDeniedException" in warning
    assert "3 record(s) dropped" in warning
    assert all(SECRET_WORDS not in r.getMessage() for r in caplog.records)


def test_a_missing_group_is_dropped_and_tried_again_not_stopped(
    caplog: pytest.LogCaptureFixture,
) -> None:
    """A task that started before its group existed must start writing once the group does — a
    missing group costs the records sent meanwhile, never the log."""
    client = FakeLogsClient(create_errors=[_AwsError("ResourceNotFoundException")])
    log = _log(client)

    with caplog.at_level(logging.WARNING):
        log.write("s", _record(1), timestamp_ms=1)
        log.flush(timeout_seconds=3.0)
        assert log.enabled
        log.write("s", _record(2), timestamp_ms=2)
        log.close()

    assert log.dropped == 1
    assert client.sent() == [_record(2)]
    [warning] = _warnings_from_the_log(caplog)
    assert "ResourceNotFoundException" in warning


def test_a_client_that_cannot_be_built_drops_that_batch_and_is_tried_again() -> None:
    client = FakeLogsClient()
    attempts: list[int] = []

    def _factory() -> FakeLogsClient:
        attempts.append(1)
        if len(attempts) == 1:
            raise RuntimeError("Unable to locate credentials")
        return client

    log = CloudWatchConversationLog(GROUP, client_factory=_factory, flush_interval_seconds=60)
    log.write("s", _record(1), timestamp_ms=1)
    log.flush(timeout_seconds=3.0)
    log.write("s", _record(2), timestamp_ms=2)
    log.close()

    assert log.dropped == 1
    assert client.sent() == [_record(2)]


def test_a_full_queue_drops_and_counts_instead_of_blocking() -> None:
    client = FakeLogsClient()
    sending = threading.Event()
    release = threading.Event()

    def _slow_factory() -> FakeLogsClient:
        sending.set()
        release.wait(5.0)
        return client

    log = CloudWatchConversationLog(
        GROUP, client_factory=_slow_factory, queue_size=2, flush_interval_seconds=60
    )
    log.write("s", _record(0), timestamp_ms=0)
    log.flush()
    assert sending.wait(3.0), "the sending thread never started its batch"

    started = time.monotonic()
    for n in range(1, 4):
        log.write("s", _record(n), timestamp_ms=n)
    assert time.monotonic() - started < 0.5, "a full queue must never block the caller"
    assert log.dropped == 1

    release.set()
    log.close()
    assert [r["text"] for r in client.sent()] == ["hello 0", "hello 1", "hello 2"]


def test_events_cloudwatch_rejects_are_counted() -> None:
    client = FakeLogsClient(rejected={"tooOldLogEventEndIndex": 1})
    log = _log(client)

    log.write("s", _record(1), timestamp_ms=1)
    log.write("s", _record(2), timestamp_ms=2)
    log.close()

    assert log.dropped == 1


def test_writing_never_raises() -> None:
    log = _log(FakeLogsClient())
    circular: dict[str, Any] = {"v": 1}
    circular["self"] = circular

    log.write("s", circular, timestamp_ms=1)
    log.close()
    log.write("s", _record(1), timestamp_ms=1)  # after close

    assert log.dropped == 2


# --- the record's size limit ---------------------------------------------------------------------


def test_a_small_record_is_never_cut() -> None:
    record = _record(1)
    assert json.loads(encode_event(record)) == record


@pytest.mark.parametrize(
    "text",
    [
        "x" * 400_000,
        '"' * 300_000,  # every character doubles when escaped
        "é" * 200_000,  # two bytes each
        "ok " * 50_000 + '"' * 100_000,  # cheap head, expensive tail
    ],
    ids=["ascii", "escaped", "multibyte", "mixed"],
)
def test_an_oversized_text_is_cut_to_fit_and_marked(text: str) -> None:
    record = {"v": 1, "event": "assistant_turn", "session_id": "s1", "text": text}

    message = encode_event(record)

    assert len(message.encode("utf-8")) <= MAX_EVENT_BYTES
    decoded = json.loads(message)
    assert decoded["text"].endswith(TRUNCATION_MARKER)
    kept = decoded["text"].removesuffix(TRUNCATION_MARKER)
    assert text.startswith(kept)
    # Near the limit, not most of the text gone: an escaped or multibyte text is cut by what it
    # costs, not by its length (a cut by length alone kept nothing of the escaped case).
    assert len(json.dumps(kept, ensure_ascii=False).encode()) > MAX_EVENT_BYTES * 0.75
    assert {k: v for k, v in decoded.items() if k != "text"} == {
        "v": 1,
        "event": "assistant_turn",
        "session_id": "s1",
    }


def test_an_oversized_tool_result_keeps_its_ids_and_is_cut_as_text() -> None:
    record = {
        "v": 1,
        "event": "tool_result",
        "session_id": "s1",
        "tool": "search_providers",
        "tool_call_id": "call_1",
        "result": {"providers": [{"name": "Sharp & Co", "blurb": "y" * 1000}] * 400},
    }

    decoded = json.loads(encode_event(record))

    assert decoded["tool"] == "search_providers" and decoded["tool_call_id"] == "call_1"
    assert isinstance(decoded["result"], str) and decoded["result"].endswith(TRUNCATION_MARKER)
    assert decoded["result"].startswith('{"providers":[{"name":"Sharp & Co"')


def test_an_oversized_record_reaches_cloudwatch_within_the_event_limit() -> None:
    client = FakeLogsClient()
    log = _log(client)

    log.write("s", {"v": 1, "event": "user_turn", "text": "z" * 500_000}, timestamp_ms=1)
    log.close()

    [event] = client.puts[0]["events"]
    assert len(event["message"].encode("utf-8")) + 26 <= 256 * 1024
    assert log.dropped == 0


# --- records (schema v1) -------------------------------------------------------------------------

_MOMENT = datetime(2026, 10, 7, 9, 14, 3, 120_000, tzinfo=UTC)


def _recorder(log: Any, **kwargs: Any) -> ConversationRecorder:
    kwargs.setdefault("service", "agents")
    kwargs.setdefault("channel", "text")
    kwargs.setdefault("session_id", "s1")
    return ConversationRecorder(log, now=lambda: _MOMENT, **kwargs)


def test_records_are_flat_schema_v1_objects() -> None:
    log = RecordingConversationLog()
    recorder = _recorder(log, thread_id="u1:s1", user_id="u1")

    recorder.user_turn("find me a barber")
    recorder.tool_call("search_providers", "call_1", {"query": "barber"})
    recorder.tool_result("search_providers", "call_1", {"providers": []})
    recorder.assistant_turn("Sharp & Co has 3pm.")

    base = {
        "v": 1,
        "ts": "2026-10-07T09:14:03.120Z",
        "service": "agents",
        "channel": "text",
        "session_id": "s1",
        # No call was named: the session stands in for it.
        "call_id": "s1",
        "thread_id": "u1:s1",
        "user_id": "u1",
    }
    assert log.records == [
        {**base, "seq": 1, "event": "user_turn", "text": "find me a barber"},
        {
            **base,
            "seq": 2,
            "event": "tool_call",
            "tool": "search_providers",
            "tool_call_id": "call_1",
            "args": {"query": "barber"},
        },
        {
            **base,
            "seq": 3,
            "event": "tool_result",
            "tool": "search_providers",
            "tool_call_id": "call_1",
            "result": {"providers": []},
        },
        {**base, "seq": 4, "event": "assistant_turn", "text": "Sharp & Co has 3pm."},
    ]
    assert set(log.streams) == {"agents/2026-10-07/s1"}
    assert set(log.timestamps_ms) == {int(_MOMENT.timestamp() * 1000)}


def test_unknown_ids_and_empty_turns_are_left_out() -> None:
    log = RecordingConversationLog()
    recorder = _recorder(log, service="voice", channel="voice")

    recorder.session_start()
    recorder.user_turn("   ")
    recorder.assistant_turn("")
    recorder.session_end()

    assert [r["event"] for r in log.records] == ["session_start", "session_end"]
    assert all("thread_id" not in r and "user_id" not in r and "text" not in r for r in log.records)
    assert log.flushes == ["voice/2026-10-07/s1"], "a session's end asks for its records to go out"


def test_stream_names_are_valid_cloudwatch_stream_names() -> None:
    assert stream_name("agents", date(2026, 10, 7), "u1:s1") == "agents/2026-10-07/u1_s1"
    assert stream_name("voice", date(2026, 10, 7), "a*b") == "voice/2026-10-07/a_b"
    assert stream_name("voice", date(2026, 10, 7), "") == "voice/2026-10-07/unknown"
    assert len(stream_name("voice", date(2026, 10, 7), "x" * 1000)) == 512


def test_a_recorder_never_raises_and_logs_no_text(caplog: pytest.LogCaptureFixture) -> None:
    class _Broken(RecordingConversationLog):
        def write(self, *_a: Any, **_k: Any) -> None:
            raise RuntimeError("boom")

        def flush(self, *_a: Any, **_k: Any) -> None:
            raise RuntimeError("boom")

    recorder = _recorder(_Broken())
    with caplog.at_level(logging.DEBUG):
        recorder.user_turn(SECRET_WORDS)
        recorder.session_end()

    assert all(SECRET_WORDS not in r.getMessage() for r in caplog.records)
    assert any("could not record a user_turn" in r.getMessage() for r in caplog.records)


# --- off unless configured (FR-016, INV-003) ------------------------------------------------------


def test_a_recorder_on_a_disabled_log_writes_nothing() -> None:
    log = RecordingConversationLog(enabled=False)
    recorder = _recorder(log)

    recorder.session_start()
    recorder.user_turn("hello")
    recorder.tool_call("t", "c", {})
    recorder.session_end()

    assert not recorder.enabled
    assert log.records == [] and log.flushes == []


@pytest.mark.parametrize("raw", [None, "", "   ", "not a group name!", "a:b", "x" * 513])
def test_the_log_is_off_for_absent_blank_and_malformed_groups(
    monkeypatch: pytest.MonkeyPatch, raw: str | None
) -> None:
    if raw is None:
        monkeypatch.delenv("CONCIERGE_CONVERSATION_LOG_GROUP", raising=False)
    else:
        monkeypatch.setenv("CONCIERGE_CONVERSATION_LOG_GROUP", raw)

    def _never(*_a: Any, **_k: Any) -> None:
        raise AssertionError("an unconfigured log must never build a CloudWatch writer")

    monkeypatch.setattr(conversation_log_module, "CloudWatchConversationLog", _never)

    assert Settings(_env_file=None).conversation_log_group is None  # type: ignore[call-arg]
    log = configure_conversation_log()
    assert isinstance(log, NullConversationLog)
    assert conversation_log() is log
    assert not log.enabled


def test_a_configured_group_turns_the_log_on_without_contacting_aws(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("CONCIERGE_CONVERSATION_LOG_GROUP", f"  {GROUP}  ")
    monkeypatch.setenv("CONCIERGE_AWS_REGION", "us-east-1")
    built: list[str] = []
    monkeypatch.setattr(
        conversation_log_module, "cloudwatch_logs_client", lambda region: built.append(region)
    )

    log = configure_conversation_log()

    assert isinstance(log, CloudWatchConversationLog) and log.enabled
    assert conversation_log() is log
    assert built == [], "no client is made until the first send, on the sending thread"
    shutdown_conversation_log(timeout_seconds=1.0)
    assert isinstance(conversation_log(), NullConversationLog)


def test_the_real_client_is_a_logs_client_in_the_configured_region() -> None:
    client = cloudwatch_logs_client("us-east-1")

    assert client.meta.service_model.service_name == "logs"
    assert client.meta.region_name == "us-east-1"
    assert client.meta.config.read_timeout == 10
