"""The realtime fast agent's vendor service, adjusted for push-to-talk, ``push_to_talk_cancel``, a
voice session that outlives the vendor's own, and function results that must always be spoken.

:class:`ConciergeRealtimeLLMService` is Pipecat's ``OpenAIRealtimeLLMService`` with five changes.
The first four are each a place where the stock service assumes server-side turn detection, a
session that hangs up to stop, a call shorter than the vendor's session limit, or a context
aggregator that always hands it results at the right moment; the fifth says what the agent's own
prompt keeps it from saying. It also reports each committed caller turn's vendor item id
(:meth:`ConciergeRealtimeLLMService.set_caller_turn_listener`), so a gate is only ever answered
from that turn's own transcript (``gate_answer.py``), and gives the agent no cancel tool for
``submit_gate_answer``, which runs asynchronously so that nothing cuts a resume off. For the same
tracker it reports what the stock receive loop drops, a caller turn the vendor could not transcribe
(``conversation.item.input_audio_transcription.failed``), and when each response ends, and says
whether one is still being generated (:attr:`ConciergeRealtimeLLMService.responding`): a bot stop
while one is, is a stall, not the end of a question (2026-10-09).
:func:`~concierge.transport.pipeline.realtime_stages` is the only place it is constructed; it is
imported lazily there, like every other vendor class.

**1. Cancelling an exchange (``PushToTalkCancelFrame``).** The app holds one session for as long
as it is open, so closing the voice sheet sends ``push_to_talk_cancel`` instead of hanging up
(``turn_signal.py``). Its interruption already stops playback, clears the vendor's input buffer and
cancels the in-flight response. Three things survive an interruption, and this class ends all three:

- A running ``ask_the_concierge`` delegation. It is registered ``cancel_on_interruption=False``
  (FR-012) so an ordinary barge-in does not kill it, and when it completes Pipecat delivers the
  result as a ``function_call_output`` followed by ``response.create`` — the caller would hear the
  answer to an exchange they had walked away from. Its task is cancelled the same way the fast
  agent's own ``cancel_ask_the_concierge`` (FR-014) cancels one: the handler unwinds on
  ``CancelledError`` before it ever reaches ``result_callback`` (``delegation.py``). A result
  already on its way back (callback called, context frame not yet here) is marked as delivered so
  it is never sent. Function calls the vendor announced but had not finished are forgotten.
- A running ``submit_gate_answer``. It is never cancelled: a resume cut off mid-commit can leave a
  booking the brain records as declined (``gate_answer.py``). So it runs to the end, and its result,
  like every other result of the cancelled exchange, is marked as delivered. Left to wait, it was
  spoken after the caller's next press, ahead of whatever they said then (2026-10-09).
- Output already in flight from the cancelled response. ``response.cancel`` takes a round trip to
  land, and audio the vendor generated before it did still arrives afterwards. Until the caller's
  next press, vendor audio and transcript deltas are dropped and new function calls are refused —
  nothing legitimate can produce either in that window, since every new response follows a press.

The frame is consumed here; nothing downstream needs it.

**2. No pre-roll replay.** With turn detection off, the stock interruption handler re-appends the
last ~0.5s of caller audio after clearing the vendor's buffer, so a speech onset that triggered
local VAD is not lost. In this pipeline the only interruptions come from the push-to-talk control
BEFORE any of the new hold's audio is forwarded (``turn_signal.py`` closes the gate until the press,
and system frames keep their order), so that buffer only ever holds the PREVIOUS hold's tail.
Replaying it prefixed every turn after the first with the end of the one before — and after a
cancel, would have fed the abandoned hold into the next turn. The replay is a no-op here and the
buffer is emptied instead.

**3. Replacing the vendor session without the caller noticing (2026-10-03).** OpenAI ends a
Realtime session after 60 minutes (``session_expired``), and the stock service never reconnects:
when its websocket closes, or any vendor error event ends its receive loop ("errors are fatal"),
the bot goes silent for the rest of a voice session the app now holds open for hours. So:

- **Unexpected end.** When the receive loop ends for any reason but our own disconnect, a fresh
  vendor session is opened in the background with the same configuration (the same constructor
  ``Settings`` — instructions, tools, voice, turn detection off — sent by the stock
  ``session.created`` handling, plus the same seed items the session started with) and the call
  carries on. Vendor errors are logged, not surfaced: the client never sees an error message for
  a connection it does not know exists.
- **Scheduled rotation.** Before the vendor's limit, the session is replaced proactively — after
  ``rotate_after_seconds``, and never later than ``_EXPIRY_MARGIN_SECONDS`` before the
  ``expires_at`` the vendor reports — but only at a quiet moment: no hold, the bot not speaking, no
  response pending, no function call running, and nothing for ``_QUIET_SECONDS``. Until then it
  waits; if the vendor ends the session first, the unexpected-end path takes over.
- **What a replacement must not lose.** While it runs, caller audio is buffered rather than sent
  to a dead socket. A hold that was in progress is re-sent to the new session from its first byte
  (the old session's buffer is gone), and a release that landed meanwhile — or one whose reply had
  not started when the old session died — is committed there, so the caller's turn is still
  answered. A delegation result for a call the old session made cannot be a ``function_call_output``
  on the new one (that call does not exist there), so it is added as a system message carrying the
  result instead, and the reply is requested once it is in.
- **What it does lose.** The vendor's short-term memory of the conversation — the new session
  starts from the seed. The brain keeps the thread, so anything delegated is unaffected; a reply
  already playing when the old session died is cut short.
- **Storms.** Attempts back off (``reconnect_backoff_seconds``) and are capped, and at most
  ``_MAX_REPLACEMENTS_PER_WINDOW`` replacements may start inside ``_REPLACEMENT_WINDOW_SECONDS``. If
  the vendor cannot be reached within either bound, a fatal error ends the voice session, the
  peer is disconnected, and the app re-dials.

**4. Delivering function results (2026-10-06).** On a dev call the brain answered an
``ask_the_concierge`` delegation in time and the caller heard nothing for 95 s. The stock path from
``result_callback`` to the vendor has three places that drop a result without a trace:

- Pipecat's assistant aggregator pushes the updated context to this service only while its own
  "user speaking" flag is clear, and never retries. ``turn_signal.py`` emits a start-of-turn frame
  on every press but an end-of-turn frame only when the hold is long enough to commit, so one short
  tap left the flag set and every later result in the session stayed in the context unsent.
- The first context frame the stock service sees is taken as its starting point: every result in
  it is marked delivered without a ``function_call_output``, and the whole context is replayed
  into the vendor's conversation as a "previously saved conversation" message. Nothing in this
  pipeline pushes a context before the first delegation result, so result #1 of every session
  took that path.
- A ``response.create`` the vendor refuses with ``conversation_already_has_active_response`` is
  logged at DEBUG and never asked for again — the result is in the conversation, unspoken.

So this service owns delivery and no longer trusts the aggregator's flags. It is given the
delegation context when it is built, and ``delegation.py`` tells it the moment a result is in that
context (:meth:`ConciergeRealtimeLLMService.deliver_completed_results`, wired as the result's
``on_context_updated``). Every context frame — the first included — means the same thing: results
may be waiting. Each one not yet sent goes out as its ``function_call_output`` and a response is
asked for, but only when nothing of this service's own is in the way: the caller holding the
control, the bot speaking, a response in progress (a wait ack included, point 5), a vendor session
being replaced, or a cancelled exchange. Otherwise it waits, and goes at the next safe moment: the
bot stopping, a response ending, a press ending (a release of any length or a tap, or no release
by :data:`_HELD_PRESS_SECONDS`), or a replacement catching up. A release that commits a turn puts waiting results in ahead of the commit,
so that turn's own response speaks them and no second one is asked for. A result marked quiet
(:meth:`ConciergeRealtimeLLMService.deliver_quietly`, a note for the agent rather than something to
say) is sent the same way but never asks for a response of its own.
A refused ``response.create`` is asked for again once the
active response ends. A cancel still marks its delegation's results as delivered, so nothing here
can send them. The vendor's conversation is never rebuilt from the context: the session is seeded
by ``pipeline.py`` and grows from the caller's audio. Results are marked delivered before they are
sent, so the aggregator's own context push and this service's flush can never send one twice.

**5. A greeting on every conversation, and no long silence (2026-10-06).** On dev, a caller whose
first words were a request ("I need a haircut booked") got no greeting, then 15 s of silence while
the brain worked: the prompt says nothing precedes a tool call, and nothing else on this path
fills the wait.

- **Greeting cue.** On the first release of a conversation — the session's first, or the first
  after a ``push_to_talk_cancel`` (the app's sheet closed) — a system item saying a new
  conversation has started goes in just before the commit, after any waiting results, so that
  reply greets by name, acknowledges, and delegates in one breath (``brain/voice_prompt.py``'s
  greeting rule). A release committed on a replacement vendor session carries it the same way.
- **Wait ack.** Once an ``ask_the_concierge`` delegation has run ``wait_ack_after_seconds``, one
  phrase from ``wait_ack_phrases`` is spoken, verbatim, as its own response — but only at a
  moment delivery itself would not wait for, with nothing owed and no vendor response in flight.
  Once, not on a beat (2026-10-08): it repeated every interval, which a 30s delegation timeout
  never let happen twice, and raising that timeout to 45s would have added a third utterance.
  One ack then silence — the opening ack and one check-in at most.
- **The hazard it must not create.** The vendor allows one response at a time (point 4), so a
  wait ack is one more thing delivery waits for: a result landing while it plays goes out, with
  its one ``response.create``, once the ack's ``response.done`` is in; a release that commits
  meanwhile is committed at once and its response asked for then. Nothing else creates a response
  while an ack is active, so a ``response.done``, an audio delta or a refusal in that time is the
  ack's own — a refused ack is simply not said, never asked for again as a plain response, and the
  ack's audio is never taken for the reply a committed turn is still waiting for. An ack whose
  ``response.done`` never comes is released after ``_WAIT_ACK_RESPONSE_TIMEOUT_SECONDS``. A cancel
  ends the ack and drops what waited on it; a replacement ends it and carries what waited to the
  new session like any other waiting result or turn.
- **Re-speak (T-16, #200).** What the caller missed in a gap is said again through the wait ack's
  own path (:meth:`ConciergeRealtimeLLMService.speak_again`): a response asked for with the text as
  its instructions, once nothing else is said, asked for or owed, so it collides with no delivery
  and the ack's bookkeeping (``_wait_ack_active``) covers it. It never reaches the model's tools
  (``tool_choice="none"``) and never goes back to the brain. **Word for word (T-17, #201):** the text
  is the reply's recorded spoken text, the vendor's output-audio transcript of its first delivery
  (``set_response_transcript_listener``), else the text the brain handed over; it goes out as one
  contiguous string under "Say exactly this". When the re-speak's own response is done, the listener
  hears its transcript, so the call can record whether it differed (``reply_respoken``).
  ``responding`` is true while it is in flight, so a
  transport stop mid-speech reads as a stall, not as the end of what the caller was told.
- **Opening ack (2026-10-07).** The cue only asks; on the first live call after it shipped, the
  reply was a bare ``ask_the_concierge`` call and the caller heard nothing for 15 s. So when a
  conversation's first delegation comes from a reply that said nothing, one of
  ``opening_ack_phrases`` ("Hi {name} — sure, I'm on it.") is spoken through the same path as a
  wait ack, as soon as that reply's response is done — the first wait ack, just not delayed. A
  reply that did speak (the model greeted) skips it.
- **A reply no function call carries (2026-10-15).** A tap on the confirmation card
  (``confirm_card.py``) resumes the gate outside any tool call, so its reply has no result to ride
  on. :meth:`ConciergeRealtimeLLMService.say_reply` says it through the re-speak's path, as its
  first delivery: instructions only, no tools, once nothing else is said, asked for or owed. It
  waits as long as that takes, and is never dropped unannounced: a release that commits first puts
  it into the conversation ahead of the commit (point 4), as a late result goes to a replacement
  session, and a cancel or the end of the call drops it with a log line.

Every way a delegation ends early — the app's cancel, the agent's ``cancel_ask_the_concierge`` — and
every release, commit and response is logged at INFO, never with what was said: that same call's
search was cancelled with nothing in the logs to say by whom.

INV-001: nothing here reasons, decides, or reads identity. It routes, buffers and discards vendor
events. Wait and opening acks are fixed phrases about the wait, never about the work; the caller's
first name, already in the session's seed, is the only thing filled in.
"""

from __future__ import annotations

import asyncio
import base64
import json
import logging
import math
import re
import time
from collections import deque
from collections.abc import AsyncIterator, Awaitable, Callable, Sequence
from dataclasses import dataclass
from typing import Any, Literal

import numpy as np
from pipecat.audio.utils import create_stream_resampler
from pipecat.frames.frames import (
    BotStartedSpeakingFrame,
    BotStoppedSpeakingFrame,
    Frame,
    FunctionCallFromLLM,
    InputAudioRawFrame,
    LLMFullResponseEndFrame,
    TTSStoppedFrame,
    UserStartedSpeakingFrame,
    UserStoppedSpeakingFrame,
)
from pipecat.processors.aggregators import async_tool_messages
from pipecat.processors.aggregators.llm_context import LLMContext, LLMSpecificMessage
from pipecat.processors.frame_processor import FrameDirection, FrameProcessor
from pipecat.processors.frameworks.rtvi.frames import RTVIClientMessageFrame
from pipecat.services.llm_service import FunctionCallRegistryItem
from pipecat.services.openai.realtime import events
from pipecat.services.openai.realtime.llm import OpenAIRealtimeLLMService
from pipecat.utils.errors import ErrorCategory

from concierge.transport.brand_name import fix_brand_name
from concierge.transport.delegation import (
    ASK_THE_CONCIERGE_TOOL_NAME,
    DEFAULT_DELEGATION_TIMEOUT_SECONDS,
)
from concierge.transport.gate_answer import GATE_ANSWER_TOOL_NAME
from concierge.transport.line_conversation import ConversationSwitchFrame
from concierge.transport.phrases import PhraseBag
from concierge.transport.turn_signal import (
    RTVI_CLIENT_PUSH_TO_TALK_CANCEL_TYPE,
    RTVI_CLIENT_PUSH_TO_TALK_START_TYPE,
    RTVI_CLIENT_PUSH_TO_TALK_STOP_TYPE,
    PressCutFrame,
    PushToTalkCancelFrame,
)
from concierge.voice_preload import (
    build_conversation_opening_item,
    build_late_result_item,
    build_recap_items,
)

__all__ = ["DEFAULT_RECONNECT_BACKOFF_SECONDS", "ConciergeRealtimeLLMService"]

logger = logging.getLogger(__name__)

DEFAULT_RECONNECT_BACKOFF_SECONDS = (0.0, 0.5, 1.0, 2.0, 4.0)
"""The wait before each attempt to open a replacement vendor session — one attempt per entry, so
about 7.5s of trying before the voice session is given up on."""

_EXPIRY_MARGIN_SECONDS = 300.0
"""A scheduled rotation is due at least this long before the ``expires_at`` the vendor reports, so
there is room to wait for a quiet moment before the vendor ends the session itself."""

_ROTATION_POLL_SECONDS = 5.0
"""How often the rotation watcher checks whether a due rotation can run. Read at call time."""

_QUIET_SECONDS = 2.0
"""How long nothing must have happened before a scheduled rotation may run. Read at call time."""

_VENDOR_SESSION_LIMIT_SECONDS = 3600.0
"""How long the vendor lets one session run when it reports no ``expires_at`` of its own (OpenAI:
60 minutes). Within ``_EXPIRY_MARGIN_SECONDS`` of it, a gate awaiting its answer no longer holds a
due rotation off (R8). Read at call time."""

_SESSION_READY_TIMEOUT_SECONDS = 10.0
"""How long a replacement vendor session gets to confirm its configuration (``session.updated``)
before the attempt counts as failed."""

_ADOPTED_CONNECTION_TTL_SECONDS = 30.0
"""How long the FR-009 probe's connection waits for the session's first ``_connect`` to take it
(:meth:`ConciergeRealtimeLLMService.adopt_connection`). A call whose pipeline never starts leaves
it untaken; it is closed then rather than held open at the vendor."""

_CLOSING_ADOPTED: set[asyncio.Task[None]] = set()
"""Strong references to the closes of expired adopted connections, so none is collected mid-close."""

_REPLACEMENT_WINDOW_SECONDS = 300.0
_MAX_REPLACEMENTS_PER_WINDOW = 5
"""A vendor session that dies again right after every replacement is not going to recover by
being replaced a sixth time in five minutes; the voice session is ended instead."""


def _is_refused_audio_chunk(error: Any) -> bool:
    """Whether a vendor error refuses one ``input_audio_buffer.append``'s audio and nothing more.

    The vendor reports it as ``invalid_value`` on the ``audio`` parameter ("Invalid 'audio'.
    Expected base64-encoded audio bytes ... but got empty bytes."). Every other error keeps the
    stock treatment: fatal to the vendor session, which is then replaced.
    """
    if getattr(error, "code", None) != "invalid_value":
        return False
    return getattr(error, "param", None) == "audio" or "'audio'" in str(
        getattr(error, "message", "") or ""
    )


_MAX_HELD_AUDIO_BYTES = 4 * 1024 * 1024
"""Upper bound on the current hold's audio kept for re-sending after a replacement (~2 minutes of
16 kHz mono PCM). A longer hold keeps its first part only. The hold buffer stays at the caller's
rate; it is converted to the session's rate only on the way out, so this cap and the release log's
held-seconds figure are in 16 kHz terms whatever rate the vendor takes."""

_REPLAY_CHUNK_BYTES = 64 * 1024

_HELD_PRESS_SECONDS = DEFAULT_DELEGATION_TIMEOUT_SECONDS
"""How long a press may go without its release before it stops holding anything back
(2026-10-10). Read at call time.

A release can be lost (a dropped message, a client bug). Results wait while the caller holds the
control (point 4), and so does a ``submit_gate_answer`` call waiting for the caller's transcript
(``gate_answer.py``), so a lost release silenced the call for good. Past this the press is let go
the way a release lets it go: waiting results are sent and spoken, and the gate answer tracker is
told (:meth:`ConciergeRealtimeLLMService.set_hold_expired_listener`), which takes the press as a
new turn. Nothing is committed: the caller's audio stays in the vendor's buffer for the release,
if it ever comes.

It is the delegation timeout, the longest the voice stage lets the agent wait on any of its tool
calls before ending the call itself. An answer is seconds long, so a real hold never comes near
it."""

_WAIT_ACK_POLL_SECONDS = 0.25
"""How often a due wait ack re-checks for a moment it may speak in. Read at call time."""

_WAIT_ACK_RESPONSE_TIMEOUT_SECONDS = 10.0
"""How long a wait ack's response may stay open before whatever waits on it is released anyway.
Read at call time."""

_WAIT_ACK_INSTRUCTIONS = "Say exactly this to the caller, and nothing else: {phrase}"

_RESPEAK_INSTRUCTIONS = "Say exactly this to the caller, and nothing else: "
"""T-16: the instructions a re-spoken reply goes out under, the text appended as it is (not through
``str.format``, which would read a brace in a reply as a field)."""

_RESPEAK_READY_SECONDS = 10.0
"""How long a re-speak waits for a moment nothing else is said, asked for or owed; then it is
dropped (what the caller missed stays missed, and is offered again at the next restore)."""

_TRANSCRIPTION_FAILED = "conversation.item.input_audio_transcription.failed"

_RECAP_LINES = 20
"""R1: how much of the conversation a replacement vendor session is told — the last ten exchanges,
a caller turn and a reply each."""

_RECAP_LINE_CHARS = 1000
"""R1: the most of one turn's words a recap carries; a long reply keeps its start."""


_PROMPT_ECHO_MIN_WORDS = 5
"""R9: a transcript this long that is a run of the transcription prompt's own words is the prompt
echoed back, not the caller. A shorter one ("barber", "hair and beauty") may well be the caller,
unless it is the whole prompt."""

_WORD = re.compile(r"[^\W_]+")

TranscriptFailure = Literal["empty", "punctuation", "prompt_echo", "vendor_failed"]
"""Why a caller turn has no transcript: the vendor returned nothing, only marks, its own prompt
(R9), or a ``…input_audio_transcription.failed`` event. Logged as the ``caller_transcript_failed``
step's ``reason`` (2026-10-15: 9 of 13 turns on two calls came back with no words of the caller's,
and the log could not say which of these it was)."""

_LEVEL_WINDOW_SECONDS = 0.02
"""The window a hold's audio is measured in for :class:`CallerAudio`'s ``voiced_pct``."""

_VOICED_DBFS = -40.0
"""A window at least this loud counts as voiced. Close-mic speech after the app's gain control sits
around -30 to -15 dBFS and a quiet room's floor near -60, so a hold of speech the vendor heard
clearly is mostly above it, and one of near-silence or a muffled mic mostly below."""

_SILENT_DBFS = -100
"""The level reported for digital silence, which has no logarithm."""


@dataclass(frozen=True)
class CallerAudio:
    """How a released hold's audio measured, as the vendor received it: numbers only, never the
    audio. Logged as the ``caller_audio`` step, so a turn the vendor transcribed badly can be told
    apart from a turn that was too quiet to transcribe (2026-10-15)."""

    audio_ms: int
    level_dbfs: int
    """The whole hold's RMS level, in dB below full scale."""
    peak_dbfs: int
    voiced_pct: int
    """The share of :data:`_LEVEL_WINDOW_SECONDS` windows at or above :data:`_VOICED_DBFS`."""


def _dbfs(value: float) -> int:
    return round(20 * math.log10(value / 32768)) if value > 0 else _SILENT_DBFS


def caller_audio(audio: bytes, sample_rate: int) -> CallerAudio:
    """Measure ``audio`` — 16-bit mono PCM at ``sample_rate`` — for the ``caller_audio`` step."""
    samples = np.frombuffer(audio[: len(audio) - len(audio) % 2], dtype=np.int16).astype(np.float64)
    if samples.size == 0:
        return CallerAudio(
            audio_ms=0, level_dbfs=_SILENT_DBFS, peak_dbfs=_SILENT_DBFS, voiced_pct=0
        )
    window = max(1, int(sample_rate * _LEVEL_WINDOW_SECONDS))
    whole = samples[: samples.size - samples.size % window].reshape(-1, window)
    windows = np.sqrt(np.mean(np.square(whole), axis=1)) if whole.size else np.zeros(0)
    voiced = int(np.count_nonzero(windows >= 32768 * 10 ** (_VOICED_DBFS / 20)))
    return CallerAudio(
        audio_ms=round(1000 * samples.size / sample_rate),
        level_dbfs=_dbfs(float(np.sqrt(np.mean(np.square(samples))))),
        peak_dbfs=_dbfs(float(np.max(np.abs(samples)))),
        voiced_pct=round(100 * voiced / windows.size) if windows.size else 0,
    )


_UNREADABLE_ARGUMENTS_RESULT = json.dumps(
    {"error": "This call did not run: its arguments were not a valid JSON object."}
)
"""R6: the result a function call whose arguments cannot be read is answered with, so the agent can
make the call again."""

_UNREADABLE_ARGUMENTS_RESPONSES = 2
"""R6: how many responses one caller turn's unreadable function-call arguments may ask for. After
that each such call is still answered with :data:`_UNREADABLE_ARGUMENTS_RESULT`, but no response is
asked for until the caller's next turn: a model stuck on it would otherwise loop as fast as it
replies."""

_ENDED_RESPONSE_STATUSES = frozenset({"completed", "incomplete", "cancelled", "failed"})


class _UnreadableVendorError(Exception):
    """An ``error`` event this service cannot read. Whether it was fatal cannot be told, so it ends
    the vendor session as the stock receive loop did, and the session is replaced (R3)."""


@dataclass
class _Said:
    """One line of the conversation a replacement vendor session is told (R1)."""

    by_caller: bool
    text: str | None
    item_id: str | None = None


def _words(text: str) -> list[str]:
    """``text``'s words, lowercased, without punctuation (R9)."""
    return _WORD.findall(text.lower())


def _has_run(words: list[str], run: list[str]) -> bool:
    """Whether ``run`` appears in ``words``, contiguous and in order."""
    width = len(run)
    return any(words[i : i + width] == run for i in range(len(words) - width + 1))


def _event_type(text: str) -> str | None:
    """A server message's ``type``, for a log line about it — never anything else it carries."""
    try:
        data = json.loads(text)
    except ValueError:
        return None
    kind = data.get("type") if isinstance(data, dict) else None
    return kind[:80] if isinstance(kind, str) else None


def _without_usage(text: str) -> tuple[str, Any] | None:
    """A ``response.done`` the stock parser refused, read again without its ``usage`` block —
    token counts nothing here needs — or ``None`` when it is not one, or still cannot be read."""
    try:
        data = json.loads(text)
    except ValueError:
        return None
    if not isinstance(data, dict) or data.get("type") != "response.done":
        return None
    response = data.get("response")
    if not isinstance(response, dict):
        return None
    if response.pop("usage", None) is None:
        return None
    repaired = json.dumps(data)
    try:
        return repaired, events.parse_server_event(repaired)  # type: ignore[no-untyped-call]
    except Exception:  # noqa: BLE001 - the parser raises a bare Exception for every failure
        return None


def _bare_response_done(text: str) -> tuple[str, Any] | None:
    """A ``response.done`` the stock parser refused even without its usage block, reduced to its
    end: its id and status, never what it said. ``None`` when ``text`` is not one (R3)."""
    try:
        data = json.loads(text)
    except ValueError:
        return None
    if not isinstance(data, dict) or data.get("type") != "response.done":
        return None
    response = data.get("response")
    response = response if isinstance(response, dict) else {}
    event_id, response_id, status = data.get("event_id"), response.get("id"), response.get("status")
    bare = json.dumps(
        {
            "type": "response.done",
            "event_id": event_id if isinstance(event_id, str) else "",
            "response": {
                "id": response_id if isinstance(response_id, str) else "",
                "object": "realtime.response",
                "status": status if status in _ENDED_RESPONSE_STATUSES else "incomplete",
                "status_details": None,
                "output": [],
            },
        }
    )
    try:
        return bare, events.parse_server_event(bare)  # type: ignore[no-untyped-call]
    except Exception:  # noqa: BLE001 - the parser raises a bare Exception for every failure
        return None


def _failure_reason(response: Any) -> str:
    """A failed response's error type and code, for a log line — never its message, which may quote
    what was said."""
    details = getattr(response, "status_details", None)
    error = details.get("error") if isinstance(details, dict) else getattr(details, "error", None)
    if isinstance(error, dict):
        return f"{error.get('type')}/{error.get('code')}"
    return f"{getattr(error, 'type', None)}/{getattr(error, 'code', None)}"


def _response_transcript(response: Any) -> str:
    """The words the vendor spoke in ``response``: the output-audio transcripts of its messages,
    joined. A response's ``output`` holds only what the vendor itself produced, so no message there
    needs telling apart from a caller's. ``""`` when it spoke none (a function call, a cancelled
    response)."""
    parts: list[str] = []
    for item in getattr(response, "output", None) or ():
        if getattr(item, "type", None) != "message":
            continue
        for part in getattr(item, "content", None) or ():
            transcript = getattr(part, "transcript", None)
            if isinstance(transcript, str) and transcript:
                parts.append(transcript)
    return "".join(parts)


def _is_open(websocket: Any) -> bool:
    """Whether ``websocket`` is a live ``websockets`` connection that can carry a vendor session."""
    from websockets.protocol import State

    return getattr(websocket, "state", None) is State.OPEN


async def _close_quietly(websocket: Any) -> None:
    try:
        await websocket.close()
    except Exception:  # noqa: BLE001 - a connection being let go; nothing reads its failure
        logger.debug("realtime: closing an unused vendor connection failed", exc_info=True)


class _WatchedSocket:
    """The vendor's websocket, showing each server message to ``watch`` before the stock receive
    loop reads it: the loop gets what ``watch`` returns, and nothing when that is ``None``.
    Everything else is the socket's own."""

    def __init__(self, socket: Any, watch: Callable[[Any], Awaitable[Any]]) -> None:
        self._socket = socket
        self._watch = watch

    def __getattr__(self, name: str) -> Any:
        return getattr(self._socket, name)

    def __aiter__(self) -> AsyncIterator[Any]:
        return self._messages()

    async def _messages(self) -> AsyncIterator[Any]:
        async for message in self._socket:
            readable = await self._watch(message)
            if readable is not None:
                yield readable


class ConciergeRealtimeLLMService(OpenAIRealtimeLLMService):
    """``OpenAIRealtimeLLMService`` that honours ``push_to_talk_cancel``, never replays a stale
    pre-roll, replaces its vendor session silently, and delivers function results itself — see
    the module docstring."""

    def __init__(
        self,
        *,
        context: LLMContext | None = None,
        rotate_after_seconds: float | None = None,
        reconnect_backoff_seconds: Sequence[float] = DEFAULT_RECONNECT_BACKOFF_SECONDS,
        monotonic: Callable[[], float] = time.monotonic,
        wall_clock: Callable[[], float] = time.time,
        wait_ack_after_seconds: float | None = None,
        wait_ack_phrases: Sequence[str] = (),
        opening_ack_phrases: Sequence[str] = (),
        **kwargs: Any,
    ) -> None:
        """``context`` is the delegation context the paired aggregators write function results
        into, so results can be delivered before any context frame has arrived (point 4).
        ``rotate_after_seconds`` is how long a vendor session may run before it is replaced at
        the next quiet moment; ``None`` disables scheduled rotation (a vendor that ends the session
        is still replaced). ``wait_ack_after_seconds`` is how long a delegation may run before one
        of ``wait_ack_phrases`` is said, once; ``None``, zero or no phrases keeps the line quiet
        (point 5). ``opening_ack_phrases`` are said at once when a
        conversation's first delegation comes from a reply that said nothing; ``{name}`` becomes
        the caller's first name (:meth:`set_caller_name`), or "there". None keeps that reply
        silent. ``monotonic``/``wall_clock`` are injected for tests."""
        super().__init__(**kwargs)
        if context is not None:
            self._context = context
        # Never rebuild the vendor's conversation from the context (point 4): it is seeded by
        # `pipeline.py` and grows from the caller's audio.
        self._llm_needs_conversation_setup = False
        # The FR-009 probe's open vendor connection, until the first `_connect` takes it.
        self._adopted_websocket: Any = None
        self._adopted_expiry: asyncio.TimerHandle | None = None
        self._delivery_due = False
        """A finished result is in the context, waiting for a safe moment to be sent."""
        self._response_due = False
        """The vendor holds results, or a committed turn, it has not been asked to speak yet —
        their response was deferred, or refused because another response was active."""
        self._deferred_by: str | None = None
        """Why delivery last waited, so a wait is logged once per reason, not once per attempt."""
        self._delegation_call_ids: set[str] = set()
        """``ask_the_concierge`` calls started and not yet known to be answered. A cancel marks
        each as already answered, so a result still on its way back is never sent."""
        self._exchange_cancelled = False
        """Set by a cancel, cleared by the caller's next press: while set, vendor output from the
        cancelled response is dropped and new function calls are refused."""

        self._rotate_after_seconds = rotate_after_seconds
        self._reconnect_backoff = tuple(reconnect_backoff_seconds)
        self._monotonic = monotonic
        self._wall_clock = wall_clock
        self._session_seed: Callable[[], Awaitable[None]] | None = None
        self._stopping = False
        self._replacing = False
        """True from the moment a replacement starts until the new vendor session has caught up.
        While set, caller audio is buffered, not sent, and a commit waits."""
        self._replacement_task: asyncio.Task[None] | None = None
        self._rotation_task: asyncio.Task[None] | None = None
        self._recent_replacements: deque[float] = deque()
        self._rotation_due_at: float | None = None
        self._vendor_deadline_at: float | None = None
        """When the vendor ends the current session itself, on the monotonic clock (R8)."""
        self._session_ready = asyncio.Event()
        self._lost_during_replacement = False
        # The line moved to another conversation while a replacement was already under way: the
        # session it opens may hold the old conversation's seed, so another follows it (D3).
        self._moved_during_replacement = False
        """The vendor session a replacement just opened ended too, before the replacement
        finished. The attempt fails if it is still waiting; otherwise another replacement follows."""
        self._response_deferred = False
        self._commit_after_replacement = False
        self._redo_turn = False
        self._holding = False
        self._press_open = False
        """A press began (``UserStartedSpeakingFrame``) and nothing has ended it yet: no release, no
        cancel, no cut. Unlike :attr:`_holding` it outlasts :data:`_HELD_PRESS_SECONDS`, so a very
        long hold's release still commits; a release with none open commits nothing (R10)."""
        self._hold_ceiling_task: asyncio.Task[None] | None = None
        """Lets go of a press whose release never comes (:data:`_HELD_PRESS_SECONDS`)."""
        self._hold_audio = bytearray()
        self._hold_generation = 0
        """Bumped whenever the hold buffer stops being the hold a replay started on: a press the
        media path's loss cut (T-18), a new press, or a press's interruption landing mid-replacement
        (R5). A vendor-session replay in flight compares it before every append and once more
        before it hands over, so neither a cut press's audio nor an earlier hold's reaches the new
        session as part of a newer one."""
        self._bot_speaking = False
        self._response_pending = False
        self._turn_reply_pending = False
        self._last_activity_at = -math.inf
        self._vendor_call_ids: set[str] = set()
        """Function calls the CURRENT vendor session made. On replacement the unanswered ones
        become orphans: their results cannot be a ``function_call_output`` on the new session."""
        self._orphaned_call_ids: set[str] = set()
        self._orphaned_results: list[events.ConversationItem] = []

        self._greet_next_turn = True
        """The next release starts a conversation: the session's first, or the first after a
        cancel. Cleared once its greeting cue is sent (point 5)."""
        phrases = tuple(wait_ack_phrases)
        self._wait_ack_after_seconds = (
            wait_ack_after_seconds
            if wait_ack_after_seconds is not None and wait_ack_after_seconds > 0 and phrases
            else None
        )
        self._wait_ack_bag = PhraseBag(phrases)
        self._wait_ack_task: asyncio.Task[None] | None = None
        self._wait_ack_active = False
        """A wait ack's response is in flight: delivery waits, and no other response is created
        until it ends."""
        self._wait_ack_done = asyncio.Event()
        self._respeaking = False
        """A re-spoken reply's response is in flight (:meth:`speak_again`), in ``responding``."""
        self._respeak_task: asyncio.Task[None] | None = None
        self._respeak_undo: Callable[[], None] | None = None
        """Takes back what the in-flight re-speak's ``on_sent`` expected (see :meth:`speak_again`)."""
        self._replies_owed: deque[str] = deque()
        """Replies to say that no function call carries (:meth:`say_reply`), oldest first. The
        caller's conversation: never logged."""
        self._say_task: asyncio.Task[None] | None = None
        self._saying_reply = False
        """An owed reply's response is in flight (:meth:`say_reply`), in ``responding``."""
        opening_phrases = tuple(opening_ack_phrases)
        self._opening_ack_bag = PhraseBag(opening_phrases)
        self._opening_ack_enabled = bool(opening_phrases)
        self._caller_first_name: str | None = None
        self._opening_turn = False
        """The turn just committed opens a conversation (its greeting cue went in) and has not
        delegated yet."""
        self._turn_spoke = False
        """The reply to the turn just committed has produced audio of its own (not an ack's)."""
        self._response_audio = False
        """The response in flight has produced audio — for its ``response.done`` log line."""
        self._hold_sample_rate = 16000
        # Caller audio is converted to the vendor session's rate at the vendor boundary only; the
        # transport and every other stage stay at 16 kHz. A stream resampler is stateful, so live
        # audio and replayed hold audio are separate streams with a resampler each (replay makes
        # its own per pass); sharing one would interleave their filter history.
        self._live_resampler = create_stream_resampler()
        self._caller_turn_listener: Callable[[str], None] | None = None
        self._transcription_failed_listener: Callable[[str, TranscriptFailure], None] | None = None
        self._caller_audio_listener: Callable[[CallerAudio], None] | None = None
        self._response_done_listener: Callable[[], None] | None = None
        self._hold_expired_listener: Callable[[], None] | None = None
        self._response_transcript_listener: Callable[[str, bool], None] | None = None
        self._quiet_call_ids: set[str] = set()
        """Calls whose result is a note for the agent, not something to say
        (:meth:`deliver_quietly`)."""
        self._failed_response_retried = False
        """R2: the vendor's response to this turn failed once and was asked for again; a second
        failure is not retried."""
        self._response_ran_call = False
        """R2: the response under way set a function call running, or had one answered. That
        call's result asks for the next response, so a failure of this one is not retried: asked
        for again, it could make the same call again, beside the first."""
        self._unreadable_arguments_answered = 0
        """R6: function calls with unreadable arguments answered this caller turn."""
        self._recap: deque[_Said] = deque(maxlen=2 * _RECAP_LINES)
        """R1: the conversation's last lines, for a replacement vendor session. The caller's
        conversation: never logged. Room for twice the lines a recap tells, so the places of caller
        turns still waiting for their transcript never push a line it tells out."""
        self._gate_awaiting: Callable[[], bool] | None = None
        self._gate_question: Callable[[], str | None] | None = None

    def set_caller_name(self, display_name: str | None) -> None:
        """The caller's name from the voice context (``pipeline.py``); its first word is what an
        opening ack calls them. It is already in the session's seed, so the vendor learns nothing
        new; it is never logged."""
        words = (display_name or "").split()
        self._caller_first_name = words[0] if words else None

    def set_session_seed(self, seed: Callable[[], Awaitable[None]]) -> None:
        """What to send a vendor session right after it opens — the same seed items the session
        started with (``pipeline.py::_seed_realtime_session_on_start``) — so a replacement starts
        from the same caller context as the first. The instructions go with every
        ``session.update`` (R7); the conversation so far follows the seed (R1)."""
        self._session_seed = seed

    def set_open_gate_source(
        self, awaiting: Callable[[], bool], question: Callable[[], str | None]
    ) -> None:
        """Where to read whether a gate's question is waiting for the caller's answer, and the
        question's words: no scheduled rotation runs while one waits (R8), and a replacement is
        told the question (R1). The words are the caller's conversation: never logged."""
        self._gate_awaiting = awaiting
        self._gate_question = question

    def set_caller_turn_listener(self, listener: Callable[[str], None]) -> None:
        """Who to tell the vendor item id of each committed caller turn — reported as the vendor
        adds the item, ahead of any response to it, so ahead of any function call that turn
        makes."""
        self._caller_turn_listener = listener

    def set_transcription_failed_listener(
        self, listener: Callable[[str, TranscriptFailure], None]
    ) -> None:
        """Who to tell the vendor item id of a caller turn the vendor could not transcribe, and
        why: no transcript will ever come for it."""
        self._transcription_failed_listener = listener

    def set_caller_audio_listener(self, listener: Callable[[CallerAudio], None]) -> None:
        """Who to tell how each released hold's audio measured (:class:`CallerAudio`)."""
        self._caller_audio_listener = listener

    def set_response_done_listener(self, listener: Callable[[], None]) -> None:
        """Who to tell each time a vendor response ends."""
        self._response_done_listener = listener

    def set_response_transcript_listener(self, listener: Callable[[str, bool], None]) -> None:
        """Who to tell what the vendor said in each response of its own, once it is done (T-17,
        #201): ``listener(transcript, respeak)``, the response's output-audio transcript, and
        whether the response was a re-spoken reply (:meth:`speak_again`). Wait acks and the output
        of a cancelled exchange are not reported. A re-spoken reply is reported even with no
        transcript (``""``), so its record is written exactly once. The words are the caller's
        conversation: the listener must not log them."""
        self._response_transcript_listener = listener

    def set_hold_expired_listener(self, listener: Callable[[], None]) -> None:
        """Who to tell when a press is let go of without its release (:data:`_HELD_PRESS_SECONDS`)."""
        self._hold_expired_listener = listener

    @property
    def responding(self) -> bool:
        """A response this service asked for has not ended yet: what the bot is playing may still
        be being generated."""
        return self._response_pending or self._respeaking or self._saying_reply

    def deliver_quietly(self, tool_call_id: str) -> None:
        """``tool_call_id``'s result is a note for the agent, not something to say: it goes into
        the vendor's conversation like any other result, but never asks for a response of its own
        (point 4)."""
        self._quiet_call_ids.add(tool_call_id)

    # --- lifecycle -------------------------------------------------------------------------

    async def setup(self, setup: Any) -> None:
        # Pipecat 1.12 connects here, not in `start`. Stamped before connecting, so the vendor's
        # own deadline from `session.created` still clamps it rather than being overwritten later.
        self._vendor_session_opened()
        await super().setup(setup)

    # --- the FR-009 probe's connection, handed over ----------------------------------------

    def adopt_connection(self, websocket: Any) -> None:
        """Take the FR-009 probe's open vendor connection as the first session's.

        The probe used to be closed and a second connection opened when the pipeline set up: one
        more handshake to the vendor on every call, about half of the 2.7 s the server spent before
        a call was ready (measured 2026-10-14). The first ``_connect`` now takes this one instead —
        same URL, same key — and only dials when it is no longer open. Untaken after
        ``_ADOPTED_CONNECTION_TTL_SECONDS`` it is closed."""
        self._discard_adopted()
        self._adopted_websocket = websocket
        self._adopted_expiry = asyncio.get_running_loop().call_later(
            _ADOPTED_CONNECTION_TTL_SECONDS, self._expire_adopted, websocket
        )

    def _take_adopted(self) -> Any:
        websocket, self._adopted_websocket = self._adopted_websocket, None
        if self._adopted_expiry is not None:
            self._adopted_expiry.cancel()
            self._adopted_expiry = None
        return websocket

    def _discard_adopted(self) -> None:
        websocket = self._take_adopted()
        if websocket is not None:
            task = asyncio.ensure_future(_close_quietly(websocket))
            _CLOSING_ADOPTED.add(task)
            task.add_done_callback(_CLOSING_ADOPTED.discard)

    def _expire_adopted(self, websocket: Any) -> None:
        if self._adopted_websocket is websocket:
            logger.info("realtime: the probe's vendor connection was never taken; closed")
            self._discard_adopted()

    async def release_adopted_connection(self) -> None:
        """Close a handed-over connection that no session took (setup failed after the probe)."""
        websocket = self._take_adopted()
        if websocket is not None:
            await _close_quietly(websocket)

    async def _connect(self) -> None:
        adopted = self._take_adopted()
        if adopted is not None:
            if self._websocket is None and _is_open(adopted):
                self._websocket = adopted
                self._receive_task = self.create_task(self._receive_task_handler())  # type: ignore[assignment]
                return
            # Closed while it waited (or a stand-in that cannot carry a session): dial as before.
            await _close_quietly(adopted)
        await super()._connect()  # type: ignore[no-untyped-call]

    async def start(self, frame: Any) -> None:
        self._stopping = False
        await super().start(frame)
        if self._rotate_after_seconds is not None:
            self._rotation_task = self.create_task(self._rotate_when_due())

    async def stop(self, frame: Any) -> None:
        await self._stop_own_tasks()
        await super().stop(frame)

    async def cancel(self, frame: Any) -> None:
        await self._stop_own_tasks()
        await super().cancel(frame)

    async def cleanup(self) -> None:
        await self._stop_own_tasks()
        await self.release_adopted_connection()
        await super().cleanup()  # type: ignore[no-untyped-call]

    async def _stop_own_tasks(self) -> None:
        self._stopping = True
        if self._replies_owed:
            logger.warning(
                "realtime: the call ended with %d owed reply(s) never said", len(self._replies_owed)
            )
            self._replies_owed.clear()
        for task in (
            self._rotation_task,
            self._replacement_task,
            self._wait_ack_task,
            self._respeak_task,
            self._hold_ceiling_task,
            self._say_task,
        ):
            if task is not None and task is not asyncio.current_task():
                await self.cancel_task(task)
        self._rotation_task = None
        self._replacement_task = None
        self._wait_ack_task = None
        self._respeak_task = None
        self._hold_ceiling_task = None
        self._say_task = None

    # --- frames ----------------------------------------------------------------------------

    async def process_frame(self, frame: Frame, direction: FrameDirection) -> None:
        if isinstance(frame, PushToTalkCancelFrame):
            # The base bookkeeping every processor runs (observers, metrics), but not the vendor
            # service's own handling, which would forward the frame downstream.
            await FrameProcessor.process_frame(self, frame, direction)
            await self._cancel_exchange()
            return
        if isinstance(frame, PressCutFrame):
            await FrameProcessor.process_frame(self, frame, direction)
            await self._drop_cut_press()
            return
        if isinstance(frame, ConversationSwitchFrame):
            await FrameProcessor.process_frame(self, frame, direction)
            self._begin_new_conversation(frame.seed)
            return
        self._observe(frame)
        await super().process_frame(frame, direction)
        if self._delivery_due or self._response_due:
            # The bot stopping and the end of a press — a release of any length, a tap or a cancel
            # — are moments a waiting result may now be safe to send (point 4).
            if isinstance(frame, BotStoppedSpeakingFrame) or (
                isinstance(frame, RTVIClientMessageFrame)
                and frame.type
                in (RTVI_CLIENT_PUSH_TO_TALK_STOP_TYPE, RTVI_CLIENT_PUSH_TO_TALK_CANCEL_TYPE)
            ):
                await self._deliver()

    def _observe(self, frame: Frame) -> None:
        """Track what a scheduled rotation must not interrupt, and what a replacement must
        re-send."""
        if isinstance(frame, UserStartedSpeakingFrame):
            # The next press: a new exchange may produce output again, and its hold starts here.
            self._exchange_cancelled = False
            self._holding = True
            self._press_open = True
            self._hold_audio.clear()
            self._hold_generation += 1  # a replay in flight is replaying another hold now (R5)
            self._live_resampler = create_stream_resampler()  # a new hold is a new stream
            self._commit_after_replacement = False
            self._redo_turn = False
        elif isinstance(frame, RTVIClientMessageFrame):
            if frame.type == RTVI_CLIENT_PUSH_TO_TALK_START_TYPE:
                self._holding = True
                logger.info("realtime: press")
                self._watch_hold(self.create_task(self._let_go_of_unreleased_press()))
            elif frame.type in (
                RTVI_CLIENT_PUSH_TO_TALK_STOP_TYPE,
                RTVI_CLIENT_PUSH_TO_TALK_CANCEL_TYPE,
            ):
                self._holding = False
                # Always after the release frame it follows, if any: a tap too short to commit sends
                # only this, and a release frame after it is a stray (R10).
                self._press_open = False
                self._watch_hold(None)
            else:
                return
        elif isinstance(frame, BotStartedSpeakingFrame):
            self._bot_speaking = True
        elif isinstance(frame, BotStoppedSpeakingFrame):
            self._bot_speaking = False
        elif isinstance(frame, UserStoppedSpeakingFrame):
            # A committed release: the hold is over here, not only at the stop message that follows
            # it. A replacement catching up in between would otherwise still see the caller holding,
            # hand the replay to the live path and commit nothing, and the stop message commits
            # nothing either (R4).
            self._holding = False
            self._watch_hold(None)
        else:
            return
        self._touch()

    def _touch(self) -> None:
        self._last_activity_at = self._monotonic()

    def _watch_hold(self, task: asyncio.Task[None] | None) -> None:
        if self._hold_ceiling_task is not None:
            self._hold_ceiling_task.cancel()
        self._hold_ceiling_task = task

    async def _let_go_of_unreleased_press(self) -> None:
        """Let go of a press, as its release would, once it has gone without one for
        :data:`_HELD_PRESS_SECONDS`."""
        await asyncio.sleep(_HELD_PRESS_SECONDS)
        if not self._holding:
            return
        logger.info(
            "realtime: no release %.0fs after the press; results no longer wait for one",
            _HELD_PRESS_SECONDS,
        )
        self._holding = False
        self._hold_ceiling_task = None
        if self._hold_expired_listener is not None:
            self._hold_expired_listener()
        if self._delivery_due or self._response_due:
            await self._deliver()

    async def _drop_cut_press(self) -> None:
        """Drop the press the media path's loss cut short (T-18, FR-020/FR-021).

        Deliberately NOT :meth:`_cancel_exchange`: the call stays fully alive (FR-012), so an
        in-flight delegation, a waiting result or an open hold is left exactly as it is. Only the
        press goes: its audio in the vendor's input buffer, both local copies of it (the hold
        buffer a replacement replays from, and the vendor service's pre-roll), and the press
        itself, so a result that waited for its release may now be delivered.
        """
        self._hold_generation += 1
        self._holding = False
        self._press_open = False
        self._watch_hold(None)
        self._hold_audio.clear()
        self._user_audio_preroll_buffer.clear()
        self._commit_after_replacement = False
        self._redo_turn = False
        self._touch()
        await self.send_client_event(events.InputAudioBufferClearEvent())
        if self._delivery_due or self._response_due:
            await self._deliver()

    async def _cancel_exchange(self) -> None:
        """End what the cancel's interruption (handled just before this frame) left running."""
        logger.info(
            "realtime: exchange cancelled by the app (push_to_talk_cancel); %d running "
            "delegation(s) dropped",
            self._running_delegations(),
        )
        self._exchange_cancelled = True
        self._opening_turn = False
        self._holding = False
        self._press_open = False
        self._hold_audio.clear()
        self._commit_after_replacement = False
        self._redo_turn = False
        self._turn_reply_pending = False
        self._orphaned_results.clear()
        self._response_deferred = False
        self._response_due = False
        # The sheet closed: the next press opens a new conversation, greeted again. The ack's own
        # response is cancelled by the interruption, and nothing that waited on it is still wanted.
        self._greet_next_turn = True
        await self._stop_wait_ack()
        self._finish_wait_ack()
        if self._replies_owed:
            # Like every other result of the exchange: never said once the caller walked away.
            logger.info(
                "realtime: %d owed reply(s) of the cancelled exchange will not be said",
                len(self._replies_owed),
            )
            self._replies_owed.clear()
        self._touch()
        # Whatever audio was held never gets committed: drop the local pre-roll copy and clear the
        # vendor's buffer once more, so the guarantee does not rest on how the interruption
        # handler treated it.
        self._user_audio_preroll_buffer.clear()
        await self.send_client_event(events.InputAudioBufferClearEvent())
        # A function call the vendor announced but had not finished belongs to the cancelled
        # response; forgetting it means its arguments arriving later start nothing.
        self._pending_function_calls.clear()
        await self._cancel_function_call(ASK_THE_CONCIERGE_TOOL_NAME)
        self._completed_tool_calls.update(self._delegation_call_ids)
        self._delegation_call_ids.clear()
        # Every other result of the exchange too, a `submit_gate_answer` still running included
        # (point 1): it belongs to an exchange the caller walked away from.
        dropped = (self._vendor_call_ids | self._orphaned_call_ids) - self._completed_tool_calls
        if dropped:
            logger.info(
                "realtime: results of %d unanswered function call(s) of the cancelled exchange "
                "will not be sent: %s",
                len(dropped),
                sorted(dropped),
            )
        self._completed_tool_calls.update(dropped)

    async def run_function_calls(self, function_calls: Sequence[FunctionCallFromLLM]) -> None:
        if self._exchange_cancelled:
            logger.info(
                "realtime: ignoring %d function call(s) from a cancelled exchange",
                len(function_calls),
            )
            return
        # Recorded BEFORE the calls start: starting one awaits before its task exists, and a cancel
        # landing in that gap must still be able to suppress its result.
        self._delegation_call_ids -= self._completed_tool_calls
        self._delegation_call_ids.update(
            call.tool_call_id
            for call in function_calls
            if call.function_name == ASK_THE_CONCIERGE_TOOL_NAME
        )
        self._vendor_call_ids.update(call.tool_call_id for call in function_calls)
        await super().run_function_calls(function_calls)
        if not any(call.function_name == ASK_THE_CONCIERGE_TOOL_NAME for call in function_calls):
            return
        opening = self._opening_turn and self._opening_ack_enabled
        self._opening_turn = False
        if (opening or self._wait_ack_after_seconds is not None) and (
            self._wait_ack_task is None or self._wait_ack_task.done()
        ):
            self._wait_ack_task = self.create_task(
                self._ack_while_delegating(self._wait_ack_after_seconds, opening=opening)
            )

    def _is_cancellable(self, item: FunctionCallRegistryItem) -> bool:
        # `submit_gate_answer` runs asynchronously only so a press cannot cut a resume off
        # (`gate_answer.py`); the deprecated `enable_async_tool_cancellation` would hand the agent a
        # cancel tool for it that does exactly that.
        if item.function_name == GATE_ANSWER_TOOL_NAME:
            return False
        return bool(super()._is_cancellable(item))

    async def _cancel_function_calls_by_tool_call_id(self, tool_call_id: str) -> None:
        # The agent's own `cancel_ask_the_concierge`. The stock line is DEBUG, which dev never shows.
        logger.info("realtime: the agent cancelled function call %s", tool_call_id)
        await super()._cancel_function_calls_by_tool_call_id(tool_call_id)

    # --- function results (point 4) --------------------------------------------------------

    async def deliver_completed_results(self) -> None:
        """A function result has just been added to the context: send it now if that is safe, or
        at the next moment it is. ``delegation.py`` passes this as the result's
        ``on_context_updated``."""
        await self._deliver()

    async def _handle_context(self, context: LLMContext) -> None:
        # The first context frame is no different from any later one: results may be waiting.
        self._context = context
        await self._deliver()

    def _delivery_blocked_by(self) -> str | None:
        if self._replacing:
            return "vendor session being replaced"
        if self._exchange_cancelled:
            return "exchange cancelled"
        if self._holding:
            return "caller holding"
        if self._bot_speaking:
            return "bot speaking"
        if self._wait_ack_active:
            return "wait ack speaking"
        if self._response_pending:
            return "response in progress"
        return None

    def _undelivered_results(self) -> list[tuple[str, Any]]:
        """``(tool_call_id, result)`` for every finished call in the context the vendor has not
        been sent — what the stock ``_process_completed_function_calls`` reads, without sending."""
        if self._context is None:
            return []
        results: list[tuple[str, Any]] = []
        for message in self._context.get_messages():
            if isinstance(message, LLMSpecificMessage):
                continue
            payload = async_tool_messages.parse_message(message)
            if payload is not None:
                if (
                    payload.kind == "final"
                    and payload.tool_call_id not in self._completed_tool_calls
                ):
                    results.append((payload.tool_call_id, payload.result))
                continue
            # A blocking call's result replaces its IN_PROGRESS placeholder in place.
            call_id = message.get("tool_call_id")
            content = message.get("content")
            if (
                isinstance(call_id, str)
                and call_id
                and content != "IN_PROGRESS"
                and call_id not in self._completed_tool_calls
            ):
                results.append((call_id, content))
        return results

    async def _send_results(self, results: list[tuple[str, Any]]) -> list[str]:
        """Send each result as its ``function_call_output``; returns the ids sent. Each is marked
        delivered BEFORE its send awaits, so a flush running concurrently cannot send it again."""
        sent: list[str] = []
        for call_id, result in results:
            if call_id in self._completed_tool_calls:
                continue
            self._completed_tool_calls.add(call_id)
            await self._send_tool_result(call_id, result)
            sent.append(call_id)
        if sent:
            logger.info("realtime: sent %d function result(s): %s", len(sent), sent)
        return sent

    async def _deliver(self) -> None:
        """Send waiting results and ask for the response that speaks them, unless something of
        this service's own is in the way — then wait for the next safe moment."""
        results = self._undelivered_results()
        if not results and not self._response_due:
            self._delivery_due = False
            return
        blocked_by = self._delivery_blocked_by()
        if blocked_by is not None:
            self._delivery_due = bool(results)
            if blocked_by != self._deferred_by:
                logger.info(
                    "realtime: delivery deferred (%s): %d function result(s) %s, response due: %s",
                    blocked_by,
                    len(results),
                    [call_id for call_id, _result in results],
                    self._response_due,
                )
            self._deferred_by = blocked_by
            return
        self._deferred_by = None
        self._delivery_due = False
        if self._to_speak(await self._send_results(results)):
            self._response_due = True
        elif not self._response_due:
            return  # a concurrent flush got there first, or only quiet results went in
        else:
            logger.info("realtime: asking the vendor again for the response that was waiting")
        # Sending awaited: a press, a cancel or a replacement may have landed meanwhile.
        blocked_by = self._delivery_blocked_by()
        if blocked_by is not None:
            logger.info("realtime: response deferred (%s)", blocked_by)
            return
        self._response_due = False
        await self._create_response()

    async def _send_waiting_results(self) -> bool:
        """Put every waiting result into the vendor's conversation without asking for a response:
        the caller is about to be answered anyway, and that response speaks them too. Returns
        whether any of them is to be said. Owed replies (:meth:`say_reply`) go in with them."""
        self._delivery_due = False
        self._response_due = False
        to_speak = self._to_speak(await self._send_results(self._undelivered_results()))
        return await self._send_owed_replies() or to_speak

    async def _send_owed_replies(self) -> bool:
        """Put every reply still owed into the vendor's conversation, as a late delegation result
        goes to a replacement session: the response about to be asked for says it. Returns whether
        there was one."""
        owed = list(self._replies_owed)
        self._replies_owed.clear()
        for text in owed:
            await self.send_client_event(
                events.ConversationItemCreateEvent(item=build_late_result_item(text))
            )
        if owed:
            logger.info("realtime: %d owed reply(s) go in ahead of the response", len(owed))
        return bool(owed)

    def _to_speak(self, sent: list[str]) -> bool:
        """Whether any of the results just ``sent`` is to be said, not only a quiet note."""
        return any(call_id not in self._quiet_call_ids for call_id in sent)

    # --- vendor traffic --------------------------------------------------------------------

    async def _handle_interruption(self) -> None:
        if self._replacing:
            # A press (or a cancel) while a replacement catches up: its interruption clears the
            # vendor's buffer before its `UserStartedSpeakingFrame` arrives. The rest of the old
            # hold must not follow the clear, nor be committed as a turn of its own (R5).
            self._hold_generation += 1
            self._hold_audio.clear()
            self._commit_after_replacement = False
            self._redo_turn = False
        await super()._handle_interruption()  # type: ignore[no-untyped-call]

    async def _replay_user_audio_preroll(self) -> None:
        # Never replayed in a push-to-talk pipeline: the buffer can only hold the previous hold's
        # tail (module docstring, point 2).
        self._user_audio_preroll_buffer.clear()

    def _session_input_rate(self) -> int:
        """The rate the vendor session reads caller audio at: the one configured on the session,
        else the vendor's PCM default (``PCMAudioFormat.rate``, 24 kHz)."""
        rate: Any = getattr(self._settings, "session_properties", None)
        for name in ("audio", "input", "format", "rate"):
            rate = getattr(rate, name, None)
        return int(rate) if isinstance(rate, int) else int(events.PCMAudioFormat().rate)

    async def _send_user_audio(self, frame: InputAudioRawFrame) -> None:
        if self._holding and len(self._hold_audio) < _MAX_HELD_AUDIO_BYTES:
            self._hold_audio.extend(frame.audio)
            self._hold_sample_rate = frame.sample_rate or self._hold_sample_rate
        if self._replacing:
            return  # re-sent from the hold buffer once the new vendor session is up
        # The vendor reads these bytes at the session's rate; sent as they are, 16 kHz audio plays
        # 1.5x fast and a tone comes out 1.5x higher.
        target = self._session_input_rate()
        source = frame.sample_rate or self._hold_sample_rate
        if source != target:
            frame = InputAudioRawFrame(
                audio=await self._live_resampler.resample(frame.audio, source, target),
                sample_rate=target,
                num_channels=1,
            )
        if not frame.audio:
            # A stream resampler fresh at a press holds its first input back and returns nothing.
            # The vendor refuses an empty append ("got empty bytes"), and that error ends the
            # vendor session (dev 2026-10-14: every press replaced it, five replacements ended
            # the call).
            return
        await super()._send_user_audio(frame)  # type: ignore[no-untyped-call]

    async def _send_live_audio_tail(self) -> None:
        """Send the few samples the live resampler's filter still holds, so a released hold reaches
        the vendor whole, ahead of its commit."""
        tail = await self._live_resampler.flush()
        if tail:
            payload = base64.b64encode(tail).decode("utf-8")
            await self.send_client_event(events.InputAudioBufferAppendEvent(audio=payload))

    async def _handle_user_stopped_speaking(self, frame: Any) -> None:
        if not self._press_open:
            # A stray or repeated release, or one whose press a cancel or a cut already ended. The
            # vendor's buffer holds nothing of it: committing that is the fatal
            # `input_audio_buffer_commit_empty`, and the session is replaced (R10). Not
            # `_holding`, which the release itself clears just before this (R4).
            logger.info("realtime: a release with no press open; nothing committed")
            return
        self._press_open = False
        # No audio held at a release is the media path failing, not this service (no turn exists).
        logger.info(
            "realtime: release, %.1fs of caller audio held",
            len(self._hold_audio) / (2 * self._hold_sample_rate),
        )
        if self._caller_audio_listener is not None:
            self._caller_audio_listener(
                caller_audio(bytes(self._hold_audio), self._hold_sample_rate)
            )
        if self._replacing:
            self._commit_after_replacement = True
            return
        await self._abandon_respeak()
        await self._send_live_audio_tail()
        # Results that came back during this exchange go in ahead of the commit, so the response
        # this release asks for speaks them too — one response, not two (point 4).
        await self._send_waiting_results()
        self._new_turn()
        await self._cue_greeting_if_due()
        self._turn_reply_pending = True
        if self._wait_ack_active:
            # The caller's turn is committed now; its response is asked for once the ack's has
            # ended — the vendor would refuse it meanwhile (point 5).
            await self.send_client_event(events.InputAudioBufferCommitEvent())
            self._response_due = True
            return
        self._response_pending = True
        await super()._handle_user_stopped_speaking(frame)  # type: ignore[no-untyped-call]

    async def _create_response(self) -> None:
        self._response_pending = True
        self._touch()
        await super()._create_response()

    def _has_async_tools(self) -> bool:
        # Read only to compose Pipecat's "ASYNC TOOLS" guidance into the session's instructions:
        # answer what the caller just said first, and add a late result at the end of that reply.
        # The voice prompt says to go quiet while the concierge works, then say its answer exactly
        # as given, once; the two contradict, and the prompt wins (R7). The cancellation guidance
        # (FR-014) is composed regardless.
        return False

    async def _send_session_update(self) -> None:
        # Pipecat 1.12 advertises the cancel tools only once a context frame has synced them from
        # the registry, so the update sent on connect, before any context, went out without
        # `cancel_ask_the_concierge`. Both calls rebuild from the registry and are safe to repeat.
        self._sync_cancel_tools()
        self._compose_system_instruction()  # type: ignore[no-untyped-call]
        await super()._send_session_update()  # type: ignore[no-untyped-call]

    async def _send_tool_result(self, tool_call_id: str, result: str | None) -> None:
        if tool_call_id not in self._orphaned_call_ids:
            await super()._send_tool_result(tool_call_id, result)
            return
        # The call belongs to a vendor session that no longer exists, so the new one has no call to
        # attach an output to. Carry the result as a message instead; the response that follows
        # (`_process_completed_function_calls` always requests one) speaks it.
        self._orphaned_call_ids.discard(tool_call_id)
        if result is None:
            # Nothing to carry over.
            return
        try:
            decoded = json.loads(result)
        except (TypeError, ValueError):
            decoded = result
        text = decoded if isinstance(decoded, str) else json.dumps(decoded)
        item = build_late_result_item(text)
        if self._replacing:
            self._orphaned_results.append(item)
            return
        await self.send_client_event(events.ConversationItemCreateEvent(item=item))

    async def _handle_evt_audio_delta(self, evt: Any) -> None:
        if self._exchange_cancelled:
            return
        if not self._wait_ack_active:
            # A wait ack's audio is not the reply a turn committed during it is waiting for.
            self._turn_reply_pending = False
            self._turn_spoke = True
        self._response_audio = True
        self._touch()
        await super()._handle_evt_audio_delta(evt)  # type: ignore[no-untyped-call]

    async def _handle_evt_conversation_item_added(self, evt: Any) -> None:
        item = getattr(evt, "item", None)
        if item is not None and any(
            getattr(part, "type", None) == "input_audio"
            for part in getattr(item, "content", None) or ()
        ):
            # Only the caller's committed audio carries `input_audio`: seeded and carried-over
            # items are text, and the agent's own are output audio.
            if self._caller_turn_listener is not None:
                self._caller_turn_listener(item.id)
            # Its place in the conversation, kept until its transcript fills it in (R1).
            self._recap.append(_Said(by_caller=True, text=None, item_id=item.id))
        await super()._handle_evt_conversation_item_added(evt)  # type: ignore[no-untyped-call]

    async def _handle_evt_audio_transcript_delta(self, evt: Any) -> None:
        if self._exchange_cancelled:
            return
        await super()._handle_evt_audio_transcript_delta(evt)  # type: ignore[no-untyped-call]

    async def _handle_evt_response_done(self, evt: Any) -> None:
        # Nothing else is created while a wait ack is active, so a response ending then is the
        # ack's — not the reply a turn committed during it is still waiting for (point 5).
        response = getattr(evt, "response", None)
        logger.info(
            "realtime: response done (%s): status %s, audio %s, function calls %s",
            "owed reply" if self._saying_reply else "ack" if self._wait_ack_active else "reply",
            getattr(response, "status", None),
            "yes" if self._response_audio else "no",
            [
                getattr(item, "name", None)
                for item in getattr(response, "output", None) or ()
                if getattr(item, "type", None) == "function_call"
            ],
        )
        self._response_audio = False
        respoken = self._respeaking
        # An owed reply rides the wait ack's bookkeeping, but it is a reply's first delivery.
        said = self._saying_reply
        was_ack = self._wait_ack_active and not respoken and not said
        turn_reply_pending = self._turn_reply_pending
        if not self._finish_wait_ack():
            self._turn_reply_pending = False
        if self._response_transcript_listener is not None and (
            respoken or not (was_ack or self._exchange_cancelled)
        ):
            # T-17 (#201): what the vendor said in this response, to be recorded as the reply's
            # spoken text (a first delivery) or compared with it (a re-speak).
            transcript = _response_transcript(response)
            if transcript or respoken:
                self._response_transcript_listener(transcript, respoken)
        status = getattr(response, "status", None)
        own_reply = not (respoken or said or was_ack or self._exchange_cancelled)
        ran_call, self._response_ran_call = self._response_ran_call, False
        if status == "failed":
            if own_reply:
                self._retry_failed_response(response, turn_reply_pending, ran_call=ran_call)
            elif said:
                # Never asked for again as a plain response: that would be the model's own words.
                logger.warning(
                    "realtime: the vendor failed the response saying an owed reply (%s); not said",
                    _failure_reason(response),
                )
        elif (own_reply or said) and status != "cancelled":
            # A cancelled reply was cut off by the caller: its transcript holds words never played.
            if status == "completed" and own_reply:
                self._failed_response_retried = False
            self._remember(by_caller=False, text=_response_transcript(response))
        self._drop_calls_left_without_arguments(response)
        self._response_pending = False
        self._touch()
        if self._response_done_listener is not None:
            self._response_done_listener()
        if status == "failed" or getattr(response, "usage", None) is None:
            await self._close_out_response(response, failed=status == "failed")
        else:
            await super()._handle_evt_response_done(evt)
        if self._delivery_due or self._response_due:
            await self._deliver()

    def _retry_failed_response(
        self, response: Any, turn_reply_pending: bool, *, ran_call: bool
    ) -> None:
        """R2: a response the vendor failed (a server error, a rate limit). The stock handler sent
        the client an error and the caller's turn was never answered. The turn is kept and the
        response asked for once more, at the next safe moment; a second failure is given up on.
        Not when it set a function call running: that call's result asks for the next response,
        and a retry could make the same call again, beside the first."""
        if ran_call:
            logger.warning(
                "realtime: vendor response failed (%s) after a function call of it ran; its result "
                "asks for the next response",
                _failure_reason(response),
            )
            return
        if self._failed_response_retried:
            logger.warning(
                "realtime: vendor response failed again (%s); not asking again",
                _failure_reason(response),
            )
            return
        logger.warning(
            "realtime: vendor response failed (%s); asking for it once more",
            _failure_reason(response),
        )
        self._failed_response_retried = True
        self._turn_reply_pending = turn_reply_pending
        self._response_due = True

    def _drop_calls_left_without_arguments(self, response: Any) -> None:
        """A function call whose response ended before its arguments did (failed, cancelled) will
        never get them: left pending, it would hold off every scheduled rotation (R6)."""
        for item in getattr(response, "output", None) or ():
            call_id = getattr(item, "call_id", None)
            if call_id and self._pending_function_calls.pop(call_id, None) is not None:
                logger.info(
                    "realtime: function call %s ended without its arguments; dropped", call_id
                )

    async def _close_out_response(self, response: Any, *, failed: bool) -> None:
        """The stock handler's end of a response, for one it cannot take: it reads the usage block
        unguarded, and turns a failure into an error for the client (R2)."""
        await self.stop_processing_metrics()
        if self._current_audio_response is not None:
            await self.push_frame(TTSStoppedFrame())
        await self.push_frame(LLMFullResponseEndFrame())
        self._current_assistant_response = None
        if failed:
            return
        for item in getattr(response, "output", None) or ():
            await self._call_event_handler("on_conversation_item_updated", item.id, item)

    async def _handle_evt_function_call_arguments_done(self, evt: Any) -> None:
        try:
            arguments = json.loads(evt.arguments)
        except (TypeError, ValueError):
            arguments = None
        if isinstance(arguments, dict):
            if evt.call_id in self._pending_function_calls:
                self._response_ran_call = True  # the stock handler runs it (R2)
            await super()._handle_evt_function_call_arguments_done(evt)  # type: ignore[no-untyped-call]
            return
        # R6: the stock handler logged the parse failure and left the call pending for good —
        # nothing answered it, and a pending call holds off every scheduled rotation. It is
        # answered with an error the agent can act on, and a response asked for. The arguments
        # are never logged: they carry what the caller asked for.
        item = self._pending_function_calls.pop(evt.call_id, None)
        if item is None or self._exchange_cancelled:
            return
        logger.warning(
            "realtime: function call %s (%s) came with arguments that are not a JSON object; "
            "answered with an error",
            evt.call_id,
            getattr(item, "name", None),
        )
        self._completed_tool_calls.add(evt.call_id)
        self._response_ran_call = True
        await self._send_tool_result(evt.call_id, _UNREADABLE_ARGUMENTS_RESULT)
        self._unreadable_arguments_answered += 1
        if self._unreadable_arguments_answered > _UNREADABLE_ARGUMENTS_RESPONSES:
            if self._unreadable_arguments_answered == _UNREADABLE_ARGUMENTS_RESPONSES + 1:
                logger.warning(
                    "realtime: %d function calls this turn came with unreadable arguments; no "
                    "response asked for until the caller's next turn",
                    self._unreadable_arguments_answered,
                )
            return
        self._response_due = True
        await self._deliver()

    async def _maybe_handle_evt_retrieve_conversation_item_error(self, evt: Any) -> bool:
        # The stock receive loop offers every vendor error event here first, and skips its own
        # handling when this returns True. Its own handling of this one is a DEBUG line: the
        # response it refused would never be asked for again (point 4).
        if getattr(evt.error, "code", None) == "conversation_already_has_active_response":
            if self._finish_wait_ack():
                # The ack's own create (nothing else is created while one is active): it is not
                # said, and never asked for again as a plain response. What waited on it goes at
                # the active response's `response.done` (point 5).
                logger.info("realtime: vendor refused a wait ack while a response was active")
                return True
            self._response_due = True
            logger.info("realtime: vendor refused a response while another was active; will retry")
            return True
        if _is_refused_audio_chunk(evt.error):
            # One refused chunk of caller audio is at most a few milliseconds lost; replacing the
            # vendor session for it loses far more (the caller's press, the conversation), and
            # enough of them end the call.
            logger.warning(
                "realtime: vendor refused one audio chunk; the session goes on (%s)",
                getattr(evt.error, "message", None),
            )
            return True
        handled: bool = await super()._maybe_handle_evt_retrieve_conversation_item_error(evt)
        return handled

    async def _handle_evt_session_created(self, evt: Any) -> None:
        await super()._handle_evt_session_created(evt)
        expires_at = getattr(getattr(evt, "session", None), "expires_at", None)
        if not expires_at:
            return
        # The vendor's own deadline, re-based onto the monotonic clock rotation runs on.
        self._vendor_deadline_at = self._monotonic() + (expires_at - self._wall_clock())
        if self._rotate_after_seconds is not None:
            by_expiry = self._vendor_deadline_at - _EXPIRY_MARGIN_SECONDS
            if self._rotation_due_at is None or by_expiry < self._rotation_due_at:
                self._rotation_due_at = by_expiry

    async def _handle_evt_session_updated(self, evt: Any) -> None:
        if not self._replacing:
            await super()._handle_evt_session_updated(evt)  # type: ignore[no-untyped-call]
            return
        # A replacement's session is configured. Any reply requested meanwhile waits until the
        # caller's audio and any orphaned results are in (`_catch_up`), not until now.
        self._api_session_ready = True
        if self._run_llm_when_api_session_ready:
            self._run_llm_when_api_session_ready = False
            self._response_deferred = True
        self._session_ready.set()

    async def _handle_evt_error(self, evt: Any) -> None:
        # The stock handler surfaces this as an ErrorFrame — an RTVI error message on the client —
        # and its receive loop then stops. The loop stopping is what triggers a replacement now,
        # so the caller has nothing to be told.
        error = getattr(evt, "error", None)
        logger.warning(
            "realtime: vendor error ends this vendor session (%s: %s)",
            getattr(error, "code", None),
            getattr(error, "message", evt),
        )

    async def push_error(
        self,
        error_msg: str,
        exception: Exception | None = None,
        fatal: bool = False,
        category: ErrorCategory | None = None,
        force_treat_as_permanent: bool = False,
    ) -> None:
        # Keep this signature in step with `FrameProcessor.push_error`: Pipecat's function-call
        # runner passes `category` when a handler raises and settles the call only after this
        # returns, so a rejected keyword leaves that call open for the rest of the session.
        if self._replacing and not fatal:
            # Connection noise from a vendor session being replaced; not the caller's concern.
            logger.warning("realtime: during vendor session replacement: %s", error_msg)
            return
        await super().push_error(
            error_msg,
            exception=exception,
            fatal=fatal,
            category=category,
            force_treat_as_permanent=force_treat_as_permanent,
        )

    async def _receive_task_handler(self) -> None:
        if self._websocket is not None and not isinstance(self._websocket, _WatchedSocket):
            self._websocket = _WatchedSocket(self._websocket, self._watch_server_event)
        try:
            await super()._receive_task_handler()  # type: ignore[no-untyped-call]
        except asyncio.CancelledError:
            raise
        except _UnreadableVendorError:
            pass  # logged where it was read
        except Exception as exc:  # noqa: BLE001 - any failure ends this vendor session the same way
            # Its type only: a parse error quotes the raw message, the caller's words included.
            logger.warning("realtime: vendor connection failed (%s)", type(exc).__name__)
        if self._disconnecting or self._stopping:
            return  # our own disconnect
        if self._replacing:
            self._lost_during_replacement = True
            self._session_ready.set()  # wake a replacement still waiting on this session
            return
        self._replace_vendor_session("the vendor session ended")

    async def _watch_server_event(self, message: str | bytes) -> str | None:
        """Every server message, before the stock receive loop parses it; returns what that loop
        gets, or ``None`` to skip the message. Raises into the loop only for an ``error`` event it
        cannot read, which ends the vendor session as the stock loop did.

        The loop parses outside any try, so one event it could not read — a type the vendor added
        since, a shape that drifted — ended the vendor session, and the caller's press and the
        conversation with it (R3). Such an event is skipped, logged by its type only: the parse
        error quotes the whole message, the caller's words included. A ``response.done`` is never
        skipped: everything that waits on the response's end would wait for good. One whose usage
        block drifted is kept without it; one that still cannot be read is reduced to its end. An
        ``error`` is not skipped either: whether it was fatal cannot be told. The loop also has no
        branch for a failed transcription, and dropped it unseen."""
        text = message if isinstance(message, str) else message.decode("utf-8", "replace")
        try:
            evt = events.parse_server_event(text)  # type: ignore[no-untyped-call]
        except Exception as exc:  # noqa: BLE001 - the parser raises a bare Exception for every failure
            repaired = _without_usage(text) or self._bare_response_done(text, exc)
            if repaired is None:
                kind = _event_type(text)
                if kind == "error":
                    logger.warning(
                        "realtime: the vendor sent an error this service cannot read (%s); "
                        "replacing the vendor session",
                        type(exc).__name__,
                    )
                    raise _UnreadableVendorError from None
                logger.warning(
                    "realtime: skipped a vendor event this service cannot read (%s, %s)",
                    kind,
                    type(exc).__name__,
                )
                return None
            text, evt = repaired
        if evt.type == _TRANSCRIPTION_FAILED:
            await self._handle_evt_input_audio_transcription_failed(evt)
        return text

    def _bare_response_done(self, text: str, exc: Exception) -> tuple[str, Any] | None:
        """A ``response.done`` that cannot be read even without its usage block, as its end alone
        (R3). Its function calls cannot be read either; any still waiting for arguments never gets
        them, since a call's arguments come before its response's end and one response runs at a
        time, so all are dropped, as :meth:`_drop_calls_left_without_arguments` would."""
        bare = _bare_response_done(text)
        if bare is None:
            return None
        logger.warning(
            "realtime: read a vendor response.done this service cannot read (%s) as its end only",
            type(exc).__name__,
        )
        for call_id in list(self._pending_function_calls):
            del self._pending_function_calls[call_id]
            logger.info("realtime: function call %s ended without its arguments; dropped", call_id)
        return bare

    async def handle_evt_input_audio_transcription_completed(self, evt: Any) -> None:
        reason = self._unheard_reason(getattr(evt, "transcript", None) or "")
        if reason is not None:
            # R9: on silence or noise the transcription model returns its own prompt, or a lone
            # mark. That reached the client as what the caller said and the gate as their answer.
            # It is a turn the vendor could not transcribe.
            logger.info(
                "realtime: caller item %s transcribed to no words of the caller's (%s)",
                evt.item_id,
                reason,
            )
            await self._call_event_handler("on_conversation_item_updated", evt.item_id, None)
            self._forget_caller_line(evt.item_id)
            if self._transcription_failed_listener is not None:
                self._transcription_failed_listener(evt.item_id, reason)
            return
        # The transcription model does not know the brand word: "Hey Squoot" came back as "Hey
        # squid". The prompt names it; what it still mishears is spelled right here, before the
        # stock handler makes the TranscriptionFrame the app's chat, the gate and the brain all
        # read (brand_name.py).
        evt.transcript = fix_brand_name(evt.transcript)
        self._remember(by_caller=True, text=evt.transcript, item_id=evt.item_id)
        await super().handle_evt_input_audio_transcription_completed(evt)  # type: ignore[no-untyped-call]

    def _unheard_reason(self, transcript: str) -> TranscriptFailure | None:
        """Why ``transcript`` holds no words of the caller's — it is empty, punctuation only, or the
        transcription prompt, whole at any length or a run of five or more of its words (R9) — or
        ``None`` when it does."""
        words = _words(transcript)
        if not words:
            return "punctuation" if transcript.strip() else "empty"
        prompt_words = _words(self._transcription_prompt() or "")
        if not prompt_words:
            return None
        if words == prompt_words:
            # The prompt whole, however short: the brand-word prompt ("Squoot") echoes as one word.
            return "prompt_echo"
        # A partial echo shares a run of at least five words with the prompt. A short prompt
        # inside a turn is the caller using the word: "Squoot, book me a haircut".
        if len(words) >= _PROMPT_ECHO_MIN_WORDS and _has_run(prompt_words, words):
            return "prompt_echo"
        if len(prompt_words) >= _PROMPT_ECHO_MIN_WORDS and _has_run(words, prompt_words):
            return "prompt_echo"
        return None

    def _transcription_prompt(self) -> str | None:
        """The prompt the session's input transcription runs with, if any."""
        prompt: Any = getattr(self._settings, "session_properties", None)
        for name in ("audio", "input", "transcription", "prompt"):
            prompt = getattr(prompt, name, None)
        return prompt if isinstance(prompt, str) else None

    async def _handle_evt_input_audio_transcription_failed(self, evt: Any) -> None:
        # The error's code, never its message: it may quote what was heard.
        logger.info(
            "realtime: the vendor could not transcribe caller item %s (%s)",
            evt.item_id,
            getattr(getattr(evt, "error", None), "code", None),
        )
        self._forget_caller_line(evt.item_id)
        if self._transcription_failed_listener is not None:
            self._transcription_failed_listener(evt.item_id, "vendor_failed")

    # --- greeting cue and wait ack (point 5) ------------------------------------------------

    async def _cue_greeting_if_due(self) -> None:
        """Before the commit that opens a conversation, tell the agent it is one."""
        if not self._greet_next_turn:
            return
        self._greet_next_turn = False
        self._opening_turn = True
        await self.send_client_event(
            events.ConversationItemCreateEvent(item=build_conversation_opening_item())
        )
        logger.info("realtime: new conversation, greeting cue sent")

    def _new_turn(self) -> None:
        """A caller turn is about to be committed: nothing has been said in reply to it yet, and it
        opens a conversation only if its greeting cue goes in."""
        self._opening_turn = False
        self._turn_spoke = False
        self._failed_response_retried = False
        self._unreadable_arguments_answered = 0

    def _running_delegations(self) -> int:
        return sum(
            1
            for item in self._function_call_tasks.values()
            if item.function_name == ASK_THE_CONCIERGE_TOOL_NAME
        )

    def _delegation_running(self) -> bool:
        return self._running_delegations() > 0

    def _opening_ack_phrase(self) -> str | None:
        phrase = self._opening_ack_bag.draw()
        if phrase is None:
            return None
        return phrase.replace("{name}", self._caller_first_name or "there")

    def _can_speak_wait_ack(self) -> bool:
        """Nothing else is being said, asked for or owed: an ack now interrupts nobody and
        collides with no other response."""
        return (
            self._api_session_ready
            and self._delivery_blocked_by() is None
            and not self._delivery_due
            and not self._response_due
            and self._current_assistant_response is None
            and self._current_audio_response is None
        )

    async def _ack_while_delegating(self, interval: float | None, *, opening: bool = False) -> None:
        """With ``opening``, say the opening ack at the first moment that is free; then, once
        ``interval`` has passed with a delegation still running, one wait ack the same way, and
        nothing more. The interval starts after the opening ack's response ends; ``None`` stops
        after the opening ack."""
        started = self._monotonic()
        waited = False
        while True:
            if not opening:
                if interval is None or waited:
                    return
                waited = True
                await asyncio.sleep(interval)
            while self._delegation_running() and not self._can_speak_wait_ack():  # noqa: ASYNC110
                await asyncio.sleep(_WAIT_ACK_POLL_SECONDS)
            if not self._delegation_running():
                return
            if opening:
                opening = False
                if self._turn_spoke:
                    logger.info("realtime: no opening ack, the reply already spoke")
                    continue
                kind, phrase = "opening ack", self._opening_ack_phrase()
            else:
                kind, phrase = "wait ack", self._wait_ack_bag.draw()
            if phrase is None:
                return
            self._wait_ack_done.clear()
            self._wait_ack_active = True
            self._touch()
            await self.send_client_event(
                events.ResponseCreateEvent(
                    response=events.ResponseProperties(
                        instructions=_WAIT_ACK_INSTRUCTIONS.format(phrase=phrase),
                        tool_choice="none",
                    )
                )
            )
            logger.info(
                "realtime: %s spoken %.1fs into a delegation", kind, self._monotonic() - started
            )
            try:
                await asyncio.wait_for(
                    self._wait_ack_done.wait(), _WAIT_ACK_RESPONSE_TIMEOUT_SECONDS
                )
            except TimeoutError:
                if self._finish_wait_ack():
                    logger.warning("realtime: wait ack got no response.done; releasing what waits")
                    if self._delivery_due or self._response_due:
                        await self._deliver()

    def speak_again(
        self,
        text: str,
        on_sent: Callable[[], None],
        on_abandoned: Callable[[], None] | None = None,
    ) -> bool:
        """Say ``text`` to the caller again (T-16, #200): a reply they missed, in full, with no
        model call and no brain turn. Scheduled, not awaited -- the caller's wait for a quiet moment
        runs as one of this service's own tasks, so a call that ends takes it with it. Returns
        whether it was scheduled: one re-speak at a time, and none before the vendor session is
        running. ``on_sent()`` runs just before the request goes out, so whoever tracks playback
        expects the speech that starts after it to be this one (and not one that started while it
        waited). A re-speak the caller's next turn overtakes is abandoned (:meth:`_abandon_respeak`) and
        ``on_abandoned()`` runs, taking back what ``on_sent`` expected. Logs ids and counts only."""
        if self._respeak_task is not None and not self._respeak_task.done():
            return False
        try:
            self._respeak_task = self.create_task(self._speak_again(text, on_sent, on_abandoned))
        except Exception as exc:
            logger.warning("realtime: re-speak not scheduled (%s)", type(exc).__name__)
            return False
        return True

    async def _speak_again(
        self,
        text: str,
        on_sent: Callable[[], None],
        on_abandoned: Callable[[], None] | None,
    ) -> None:
        deadline = self._monotonic() + _RESPEAK_READY_SECONDS
        while not self._can_speak_wait_ack():  # noqa: ASYNC110
            if self._monotonic() >= deadline:
                logger.info("realtime: re-speak dropped, no quiet moment came")
                return
            await asyncio.sleep(_WAIT_ACK_POLL_SECONDS)
        # The wait ack's own bookkeeping: delivery waits for this response, and its audio is not the
        # reply a committed turn is waiting for.
        self._wait_ack_done.clear()
        self._wait_ack_active = True
        self._respeaking = True
        self._touch()
        on_sent()
        self._respeak_undo = on_abandoned
        await self.send_client_event(
            events.ResponseCreateEvent(
                response=events.ResponseProperties(
                    instructions=_RESPEAK_INSTRUCTIONS + text, tool_choice="none"
                )
            )
        )
        logger.info("realtime: re-speaking a missed reply (%d chars)", len(text))
        try:
            await asyncio.wait_for(self._wait_ack_done.wait(), _WAIT_ACK_RESPONSE_TIMEOUT_SECONDS)
        except TimeoutError:
            if self._finish_wait_ack():
                logger.warning("realtime: re-speak got no response.done; releasing what waits")
                if self._delivery_due or self._response_due:
                    await self._deliver()

    def say_reply(self, text: str) -> None:
        """Say ``text`` to the caller, word for word: a brain reply no function call of the agent's
        carries -- the answer to a confirmation the caller tapped on the card (``confirm_card.py``,
        2026-10-15). Its first delivery, not a re-speak, but through the same path (point 5): a
        response asked for with the text as its instructions and no tools, once nothing else is
        said, asked for or owed, so the agent can neither talk over it nor call a tool from it.

        Scheduled, not awaited, and never dropped unannounced. However long it waits for a quiet
        moment, it is still owed: a release that commits first puts it into the conversation ahead
        of the commit, so that turn's response says it (point 4). A cancel drops it with every
        other result of the exchange (point 1), and the end of the call with whatever is still
        owed; each is logged, with counts only."""
        text = text.strip()
        if not text:
            return
        self._replies_owed.append(text)
        if self._say_task is not None and not self._say_task.done():
            return
        try:
            self._say_task = self.create_task(self._say_owed_replies())
        except Exception as exc:
            logger.warning(
                "realtime: an owed reply could not be scheduled (%s)", type(exc).__name__
            )

    async def _say_owed_replies(self) -> None:
        while self._replies_owed:
            if not self._can_speak_wait_ack():
                await asyncio.sleep(_WAIT_ACK_POLL_SECONDS)
                continue
            # No await since the check: nothing else can start a response in between.
            text = self._replies_owed.popleft()
            self._wait_ack_done.clear()
            self._wait_ack_active = True
            self._saying_reply = True
            self._touch()
            await self.send_client_event(
                events.ResponseCreateEvent(
                    response=events.ResponseProperties(
                        instructions=_RESPEAK_INSTRUCTIONS + text, tool_choice="none"
                    )
                )
            )
            logger.info("realtime: saying an owed reply (%d chars)", len(text))
            try:
                await asyncio.wait_for(
                    self._wait_ack_done.wait(), _WAIT_ACK_RESPONSE_TIMEOUT_SECONDS
                )
            except TimeoutError:
                if self._finish_wait_ack():
                    logger.warning("realtime: an owed reply got no response.done; releasing")
                    if self._delivery_due or self._response_due:
                        await self._deliver()

    async def _abandon_respeak(self) -> None:
        """The caller's new turn is committed while a re-speak waits for a quiet moment or is in
        flight: the new turn comes first, so the re-speak is dropped (T-16). Its response is not
        waited for -- the turn's own response is asked for at once; if the vendor still has the
        re-speak active it refuses that one, and the refusal's path asks again at its end."""
        task, self._respeak_task = self._respeak_task, None
        if task is None or task.done() or task is asyncio.current_task():
            return
        await self.cancel_task(task)
        undo, self._respeak_undo = self._respeak_undo, None
        if self._respeaking:
            logger.info("realtime: re-speak abandoned, the caller spoke again")
            self._finish_wait_ack()
            if undo is not None:
                undo()

    def _finish_wait_ack(self) -> bool:
        """The ack's response is over, or abandoned. Returns whether one was active."""
        active = self._wait_ack_active
        self._wait_ack_active = False
        self._respeaking = False
        self._saying_reply = False
        self._respeak_undo = None
        self._wait_ack_done.set()
        return active

    async def _stop_wait_ack(self) -> None:
        task, self._wait_ack_task = self._wait_ack_task, None
        if task is not None and task is not asyncio.current_task():
            await self.cancel_task(task)

    # --- replacement -----------------------------------------------------------------------

    def _vendor_session_opened(self) -> None:
        # Until `session.created` reports the vendor's own deadline, if it does.
        self._vendor_deadline_at = self._monotonic() + _VENDOR_SESSION_LIMIT_SECONDS
        if self._rotate_after_seconds is None:
            self._rotation_due_at = None
            return
        self._rotation_due_at = self._monotonic() + self._rotate_after_seconds

    def _is_quiet(self, now: float) -> bool:
        return (
            not self._holding
            and not self._bot_speaking
            and not self._response_pending
            and self._current_assistant_response is None
            and self._current_audio_response is None
            and not self._function_call_tasks
            and not self._pending_function_calls
            and not self._orphaned_results
            and not self._delivery_due
            and not self._response_due
            and not self._wait_ack_active
            and not self._replies_owed
            # A gate's question waiting for its answer is not a quiet moment (R8), until the
            # vendor's own limit is near: the vendor ending the session mid-answer waits for no
            # quiet moment at all, and a rotation's recap carries the question over.
            and not (
                self._gate_awaiting is not None
                and self._gate_awaiting()
                and not self._near_vendor_limit(now)
            )
            and now - self._last_activity_at >= _QUIET_SECONDS
        )

    def _near_vendor_limit(self, now: float) -> bool:
        """Within the rotation margin of when the vendor ends the current session itself (R8)."""
        deadline = self._vendor_deadline_at
        return deadline is not None and now >= deadline - _EXPIRY_MARGIN_SECONDS

    async def _rotate_when_due(self) -> None:
        """Replace the vendor session before its limit, at the first quiet moment once due."""
        while True:
            await asyncio.sleep(_ROTATION_POLL_SECONDS)
            due = self._rotation_due_at
            if due is None or self._replacing or self._stopping:
                continue
            now = self._monotonic()
            if now >= due and self._is_quiet(now):
                self._replace_vendor_session("scheduled rotation before the vendor's limit")

    def _replace_vendor_session(self, reason: str, *, counted: bool = True) -> None:
        if self._stopping or self._replacing:
            return
        # Set synchronously, so audio arriving from here on is buffered rather than sent to a
        # socket that is going away.
        self._replacing = True
        self._replacement_task = self.create_task(self._replace(reason, counted=counted))

    def _begin_new_conversation(self, seed: Callable[[], Awaitable[None]] | None) -> None:
        """The line moved to another conversation (``line_conversation.py``, D3): the vendor holds
        the old one's spoken turns, so it gets a fresh session, seeded for the new conversation
        and told none of the old one's lines. The synthetic cancel just before this dropped what
        the old exchange had running; the press right after it is buffered while the session is
        replaced and replayed into the new one. Not counted toward the replacement cap: that cap
        stops a failing vendor, and a caller moving between chats is not one."""
        if seed is not None:
            self._session_seed = seed
        self._recap.clear()
        self._greet_next_turn = True
        logger.info("realtime: the line moved to another conversation")
        if self._replacing:
            self._moved_during_replacement = True
            return
        self._replace_vendor_session("the line moved to another conversation", counted=False)

    async def _replace(self, reason: str, *, counted: bool = True) -> None:
        now = self._monotonic()
        while (
            self._recent_replacements
            and now - self._recent_replacements[0] > _REPLACEMENT_WINDOW_SECONDS
        ):
            self._recent_replacements.popleft()
        if counted and len(self._recent_replacements) >= _MAX_REPLACEMENTS_PER_WINDOW:
            await self._give_up(
                f"{len(self._recent_replacements)} vendor session replacements within "
                f"{_REPLACEMENT_WINDOW_SECONDS:.0f}s"
            )
            return
        if counted:
            self._recent_replacements.append(now)
        logger.info("realtime: replacing the vendor session (%s)", reason)

        # What the old session leaves unfinished. A reply the caller asked for that never started
        # is asked for again; one already playing cannot be resumed. A reply still owed its
        # `response.create` (it waited on a wait ack, or was refused) cannot be what is playing.
        self._redo_turn = self._turn_reply_pending and (
            self._current_audio_response is None or self._response_due
        )
        self._orphaned_call_ids |= self._vendor_call_ids - self._completed_tool_calls
        self._vendor_call_ids = set()

        for attempt, delay in enumerate(self._reconnect_backoff, start=1):
            if delay:
                await asyncio.sleep(delay)
            if self._stopping:
                self._replacing = False
                return
            if await self._open_replacement():
                await self._catch_up()
                logger.info("realtime: vendor session replaced (attempt %d)", attempt)
                if self._lost_during_replacement:
                    self._lost_during_replacement = False
                    self._moved_during_replacement = False
                    self._replace_vendor_session("the replacement vendor session ended")
                elif self._moved_during_replacement:
                    self._moved_during_replacement = False
                    self._replace_vendor_session(
                        "the line moved to another conversation", counted=False
                    )
                return
            logger.warning("realtime: vendor session replacement attempt %d failed", attempt)
        await self._give_up(f"no vendor session after {len(self._reconnect_backoff)} attempts")

    async def _open_replacement(self) -> bool:
        """Drop the old vendor connection and open a configured, seeded new one."""
        completed = set(self._completed_tool_calls)
        await self._disconnect()  # type: ignore[no-untyped-call]
        # The stock disconnect forgets which results were already delivered; a late duplicate
        # would then be sent to the new session.
        self._completed_tool_calls = completed
        self._pending_function_calls.clear()
        self._response_ran_call = False
        await self._end_dead_response()
        self._session_ready.clear()
        self._lost_during_replacement = False
        await self._connect()
        if not self._websocket:
            return False
        # Before `session.created` can arrive, so the vendor's own deadline still clamps this.
        self._vendor_session_opened()
        try:
            await asyncio.wait_for(self._session_ready.wait(), _SESSION_READY_TIMEOUT_SECONDS)
        except TimeoutError:
            return False
        if self._lost_during_replacement:
            return False
        if self._session_seed is not None:
            await self._session_seed()
        await self._send_recap()
        return True

    def _remember(self, *, by_caller: bool, text: str, item_id: str | None = None) -> None:
        """A line of the conversation, for a replacement vendor session (R1). A caller's transcript
        fills in the place its turn took when committed, so a transcript arriving after the reply
        stays ahead of it."""
        text = text.strip()[:_RECAP_LINE_CHARS]
        if not text:
            return
        if item_id is not None:
            for said in self._recap:
                if said.item_id == item_id:
                    said.text = text
                    return
        self._recap.append(_Said(by_caller=by_caller, text=text, item_id=item_id))

    def _forget_caller_line(self, item_id: str) -> None:
        """A caller turn the vendor could not transcribe has no line to recap: the place it took
        when committed is given up, rather than push an older, real line out (R1)."""
        for said in self._recap:
            if said.item_id == item_id:
                self._recap.remove(said)
                return

    async def _send_recap(self) -> None:
        """Tell a replacement vendor session the conversation so far, and the gate question the
        caller is about to answer: it starts from the seed alone otherwise (R1). Counted in the
        log, never quoted."""
        turns = [(said.by_caller, said.text) for said in self._recap if said.text][-_RECAP_LINES:]
        question = (
            self._gate_question()
            if self._gate_question is not None
            and self._gate_awaiting is not None
            and self._gate_awaiting()
            else None
        )
        if question:
            question = question[:_RECAP_LINE_CHARS]
        # A conversation item's speaker is set in `voice_preload`, never here (INV-001).
        items = build_recap_items(turns, open_question=question)
        for item in items:
            await self.send_client_event(events.ConversationItemCreateEvent(item=item))
        if items:
            logger.info(
                "realtime: told the new vendor session %d line(s) of the conversation%s",
                len(turns),
                ", and the open gate question" if question else "",
            )

    async def _end_dead_response(self) -> None:
        """Close out, downstream, a response the old session will never finish."""
        if self._current_audio_response is not None:
            await self.push_frame(TTSStoppedFrame())
        if self._current_assistant_response is not None:
            await self.push_frame(LLMFullResponseEndFrame())
        self._current_audio_response = None
        self._current_assistant_response = None
        self._response_pending = False
        self._turn_reply_pending = False
        # Results the old session held unspoken went with it; it cannot be asked to speak them.
        self._response_due = False
        # So did a wait ack it was playing. Results that waited on it were never sent, and go to
        # the new session (`_catch_up`); a turn committed during it is redone there (`_replace`).
        self._finish_wait_ack()

    async def _catch_up(self) -> None:
        """Bring the new vendor session to where the caller is, then let traffic flow again."""
        for item in self._orphaned_results:
            await self.send_client_event(events.ConversationItemCreateEvent(item=item))
        results_added = bool(self._orphaned_results)
        self._orphaned_results.clear()

        if self._holding or self._commit_after_replacement or self._redo_turn:
            # The hold's audio from its first byte; anything arriving meanwhile is appended to the
            # same buffer and picked up by the next pass, so the order is kept.
            # The hold buffer is at the caller's rate; the vendor gets it at the session's, through
            # a resampler of its own (never the live one: separate streams, separate history).
            target = self._session_input_rate()
            replay = create_stream_resampler()
            sent = 0
            flushed = False
            generation = self._hold_generation
            while True:
                while sent < len(self._hold_audio):
                    chunk = bytes(self._hold_audio[sent : sent + _REPLAY_CHUNK_BYTES])
                    sent += len(chunk)
                    converted = await replay.resample(chunk, self._hold_sample_rate, target)
                    if self._hold_generation != generation:
                        # T-18: the media path's loss cut the press this replay is re-sending, or
                        # (R5) a new press began. Its audio must not reach the new session: start
                        # over from whatever is held now (nothing, or a NEW press's first audio).
                        generation = self._hold_generation
                        sent = 0
                        flushed = False
                        replay = create_stream_resampler()
                        continue
                    if not converted:
                        continue  # the resampler's first input, held back (see _send_user_audio)
                    payload = base64.b64encode(converted).decode("utf-8")
                    await self.send_client_event(events.InputAudioBufferAppendEvent(audio=payload))
                if self._hold_generation != generation:
                    # R5: a new press landed during the last append, and its buffer may already be
                    # shorter than what was sent: replay it from its first byte, on a stream of its
                    # own (no await from this check to the hand-over below).
                    generation = self._hold_generation
                    sent = 0
                    flushed = False
                    replay = create_stream_resampler()
                    continue
                if self._holding:
                    # The hold goes on: the replay stream is handed to the live path as it is, so
                    # the caller's audio stays one gapless stream (live audio is held back while
                    # replacing, so the two never run at once).
                    self._live_resampler = replay
                    break
                if flushed:
                    break
                # A finished hold: its filter tail goes out too, then one more look for arrivals.
                flushed = True
                tail = await replay.flush()
                if tail and self._hold_generation == generation:
                    payload = base64.b64encode(tail).decode("utf-8")
                    await self.send_client_event(events.InputAudioBufferAppendEvent(audio=payload))
        # No await between the last check above and this: from here audio goes straight out.
        self._replacing = False

        commit = not self._holding and (self._commit_after_replacement or self._redo_turn)
        self._commit_after_replacement = False
        self._redo_turn = False
        if commit and self._hold_audio:
            # Results that came back meanwhile go in ahead of the commit (point 4).
            await self._send_waiting_results()
            self._new_turn()
            await self._cue_greeting_if_due()
            self._response_pending = True
            self._turn_reply_pending = True
            await self.send_client_event(events.InputAudioBufferCommitEvent())
            await self.send_client_event(events.ResponseCreateEvent())
            self._response_deferred = False
            return
        if self._delivery_due and not self._holding and not self._exchange_cancelled:
            results_added = await self._send_waiting_results() or results_added
        if self._response_deferred or results_added:
            self._response_deferred = False
            await self._create_response()

    async def _give_up(self, why: str) -> None:
        self._replacing = False
        logger.error("realtime: giving up on the vendor (%s) — ending the voice session", why)
        # Fatal: the pipeline is cancelled, the peer disconnected, and the app re-dials.
        await self.push_error(f"realtime vendor unavailable: {why}", fatal=True)
