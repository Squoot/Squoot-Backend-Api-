"""The ``submit_gate_answer`` tool (`realtime-voice-front` #92/#99, FR-015/FR-016/FR-017,
INV-002/INV-003, ADR-0014) — the fast agent's ONLY way to resume an armed confirm gate.

**What this is not.** This is a lane-routing tool, not a booking tool: it forwards the caller's
verbatim spoken words to the LangGraph brain over the existing ``POST /v1/chat`` contract
(:class:`~concierge.transport.bridge.BrainBridge`), exactly as a normal spoken turn would, and lets
the brain's own gate (``brain/graph.py``, unmodified — INV-007) decide what happens next. It holds
no ``hold_*``/``confirm_booking`` capability and never will (INV-001).

**Why this is the load-bearing module of the whole epic (docs/VOICE-REALTIME.md §5.1).** A speech-
to-speech model paraphrases. If the fast agent reported "the caller agreed" instead of forwarding
"yeah, but actually…", the gate would be classifying the *model's* words, not the caller's —
exactly the authority ``classify_confirmation`` (``brain/graph.py:322``) was built to withhold from
any model. "Yeah, but…" once committed a real booking in this system; length decides and it fails
closed. So the declared schema types the answer as a **string** (never a boolean — a boolean would
let the model decide what "yes" means), and the runtime value sent to the brain is never the tool
call's own ``answer`` argument at all: it is the caller's own verbatim
:class:`~pipecat.frames.frames.TranscriptionFrame` text, captured by
:class:`VerbatimTranscriptTracker`/:class:`TranscriptCaptureProcessor` below from the SAME wire
event ``docs/VOICE-REALTIME.md`` verified (``services/openai/realtime/llm.py:975-989``,
``handle_evt_input_audio_transcription_completed`` — the caller's own STT result, pushed upstream,
never anything the model generated). The model's argument is ignored, so a paraphrase can never
reach ``iter_turn``; ``classify_confirmation`` judges the caller's words and fails closed on
anything unclear. With no transcript captured for the turn, the brain is not called and the caller
is asked again (INV-003, T-023/T-032).

Amended 2026-10-08: the handler used to raise on any difference between the argument and the
transcript. The model paraphrased a clear yes, the raise left the tool call open (a ``push_error``
override no longer matched Pipecat's signature), and the caller waited on a booking that never came.

**Sent as a spoken turn, not a tap (FR-017).** The verbatim transcript is forwarded as
``BrainBridge.iter_turn(..., message=...)`` — the SAME argument a normal spoken utterance uses,
never ``a2ui_action=`` (the tapped-card argument). This is deliberate, not incidental:
``api/__init__.py``'s ``_must_restate_gate`` exempts a tapped ``confirm`` from re-statement (a tap
is proof the caller saw the card) but withholds a *spoken* message whenever the previous turn was
interrupted before a terminal event — because the spoken restatement may never have been heard, and
the utterance that caused the interruption is exactly the one that would otherwise resume the gate.
Routing the verbatim transcript through ``message=`` means that existing, already-tested server-side
mechanism (``tests/unit/test_transport_bridge.py`` / ``api/__init__.py``) governs FR-017 for this
tool — nothing here re-implements restatement logic (INV-001). This module's own responsibility is
narrower: report whether the PREVIOUS ``submit_gate_answer`` call (or the caller's own turn) was cut
short by a barge-in interruption before this one runs.

**Heard in full, once, is enough (2026-10-09).** On a dev call the caller agreed three times and
nothing was booked: a barge-in on the tail of the first question forced a restatement, a barge-in
on that restatement forced another, and the flag carried past a "didn't catch that" into the third
answer. FR-017 exists for a caller who never heard the action; this caller had. So the barge-in
report is withheld once the gate's question has played to the end uninterrupted — later
interruptions of a re-ask or a restatement of the SAME gate no longer force another. How the
transport knows which speech was that question is :class:`VerbatimTranscriptTracker`'s docstring.

**Or a tap on the card (2026-10-15).** On dev calls #19 and #22 the caller said yes five times and
the separate transcription pass failed every time, so no answer ever reached the gate. The card
the old cascade drew is back (``confirm_card.py``): a tap sends the brain ``a2ui_action=``, never this
tool's ``message=``, through the same turn (:func:`resume_gate`). The two never both resume one
hold: a tap since the caller's turn, or still running, makes this tool's result a quiet note, and
an answer of theirs on its way turns a tap away.

INV-001/INV-004: this module never imports ``concierge.brain``, never builds a ``Principal``, and
never classifies a confirmation — it forwards the caller's own words out and lets the brain's gate
decide.
"""

from __future__ import annotations

import asyncio
import logging
import time
import uuid
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any

from pipecat.adapters.schemas.function_schema import FunctionSchema
from pipecat.frames.frames import (
    BotStartedSpeakingFrame,
    BotStoppedSpeakingFrame,
    Frame,
    InterruptionFrame,
    TranscriptionFrame,
    UserStoppedSpeakingFrame,
)
from pipecat.processors.frame_processor import FrameDirection, FrameProcessor
from pipecat.processors.frameworks.rtvi.frames import RTVIClientMessageFrame

from concierge.observability.conversation_log import ConversationRecorder
from concierge.transport.bridge import (
    BrainBridge,
    BrainBusy,
    BrainUnauthorized,
    EventType,
    StreamDropped,
    followed,
)
from concierge.transport.credentials import CredentialExpired, VoiceCredentialBinding
from concierge.transport.delegation import (
    DELEGATION_BUSY_MESSAGE,
    DELEGATION_SIGN_IN_MESSAGE,
    append_turn_event_text,
    result_properties,
)
from concierge.transport.heard import PlaybackGaps, ReplyPlayback
from concierge.transport.line_conversation import BrainSessionId, current_session_id
from concierge.transport.rtvi import gate_question_states_action
from concierge.transport.turn_signal import (
    RTVI_CLIENT_PUSH_TO_TALK_START_TYPE,
    RTVI_CLIENT_PUSH_TO_TALK_STOP_TYPE,
    PushToTalkCancelFrame,
)

if TYPE_CHECKING:
    from pipecat.services.llm_service import FunctionCallParams, LLMService

    from concierge.transport.confirm_card import ConfirmCardProcessor
    from concierge.transport.realtime import CallerAudio

__all__ = [
    "GATE_ANSWER_SCHEMA",
    "GATE_ANSWER_TOOL_NAME",
    "DEFAULT_GATE_ANSWER_RECOVERY_MESSAGE",
    "DEFAULT_GATE_ANSWER_UNHEARD_MESSAGE",
    "GATE_ANSWER_MOVED_ON_RESULT",
    "GATE_ANSWER_TAPPED_RESULT",
    "GATE_ANSWER_UNHEARD_ON_SCREEN_MESSAGE",
    "CallerMovedOn",
    "TranscriptCaptureProcessor",
    "VerbatimTranscriptTracker",
    "register_submit_gate_answer",
    "resume_gate",
]

logger = logging.getLogger(__name__)

RTVI_CLIENT_AUDIO_INTERRUPTION_TYPE = "audio_interruption"
"""T-14 (#198, FR-042): the client's RTVI message that its audio was interrupted (a call, an alarm),
``{state: "began" | "ended"}``. Speech playing in between was not heard."""

GATE_ANSWER_TOOL_NAME = "submit_gate_answer"
"""``docs/VOICE-REALTIME.md`` §5.3's exact name. Disjoint from every live brain tool name and from
``SIDE_EFFECTING_TOOLS`` — this tool never commits (INV-001); it only resumes the gate the brain
itself holds."""

DEFAULT_GATE_ANSWER_RECOVERY_MESSAGE = (
    "I'm having trouble reaching the booking system right now — let's try that again in a moment."
)
"""Spoken when submitting the gate answer times out or the brain stream drops before completing —
mirrors ``delegation.py``'s own recovery phrase: generic, never a guess at what the brain might
have said, never an invented confirmation of the write itself."""

DEFAULT_GATE_ANSWER_UNHEARD_MESSAGE = (
    "Sorry, I didn't catch that — please say yes to confirm, or no to cancel."
)
"""Spoken when ``submit_gate_answer`` is called with no caller transcript captured for the turn:
there are no caller words to resume the gate from, so the brain is not called and the caller is
asked again. The gate stays armed."""

GATE_ANSWER_MOVED_ON_RESULT = (
    "Not passed on: the caller started a new turn before this answer came through, so nothing was "
    "confirmed or cancelled. Reply to their new turn."
)
"""The result when the caller starts a new turn while ``submit_gate_answer`` still waits for their
transcript (:class:`CallerMovedOn`). A note to the agent, never a line to speak: the unheard
message's "Sorry, I didn't catch that" would be said over the caller's own new turn.

It goes to the realtime service as a quiet result (``deliver_quietly``): into the vendor's
conversation like any other, but never with a response of its own, whether it lands ahead of the
new turn's commit or after its reply has started. The reply to the new turn is the only thing said.
A tap is not a new turn and never produces this note (2026-10-09): the call goes on waiting."""

GATE_ANSWER_TAPPED_RESULT = (
    "Not passed on: the caller answered this confirmation on their screen instead, and that answer "
    "is being handled. Say nothing about it; what the concierge replies to it is said on its own."
)
"""The result when the caller answered the gate on its confirmation card (``confirm_card.py``)
before this spoken answer reached the brain, or while it was on its way: the card's answer resumes
the gate, these words never do, and one hold is never resumed twice. A note to the agent, delivered
quietly like :data:`GATE_ANSWER_MOVED_ON_RESULT`: the card's own reply is the only thing said."""

GATE_ANSWER_UNHEARD_ON_SCREEN_MESSAGE = "Sorry, I didn't catch that. Say yes or no again."
"""Spoken in place of :data:`DEFAULT_GATE_ANSWER_UNHEARD_MESSAGE` once the app has reported the
armed hold's confirmation card on its screen (``confirm_card_shown``). On 2026-10-15 (calls #19
and #22) a caller said yes five times, every transcription failed, and nothing could be booked:
the card is the way past a transcript that will not come, and a tap on it still answers the gate.
The line itself only asks for the spoken answer again and names no screen, card or button
(voice-gateway-relay-only D1): a caller may have no screen, and the brain never sends one a tap
to make."""

_RESPEAK_OWED_SECONDS = 30.0
"""T-16: a restore whose re-speak waited this long for the bot's speech to stop is stale: the
conversation has moved on, and a stop long after is not the restore's."""

_TRANSCRIPT_WAIT_SECONDS = 1.5
"""How long ``submit_gate_answer`` waits for the caller's transcript when the model calls it first.
Read at call time.

The model decides from the audio and the transcript is a separate vendor pass, so the call can win
the race: on 2026-10-09 it did by milliseconds and the caller was asked again. #169 moved
transcription to gpt-4o-transcribe, which is slower, so the race is now the common case. A short
answer's transcript lands well inside a second of the call; 1.5s covers a slow one with margin,
and is still short enough that a turn which never gets one (the caller said nothing) re-asks before
the silence reads as a dropped call. The race is real even when the vendor sends the transcript
first: the call runs straight from the vendor's receive loop, while the transcript reaches the
tracker as a frame through the pipeline. A press during the wait no longer cancels the call
(:func:`register_submit_gate_answer`). It pauses the wait, and nothing is taken while the control is
held, up to the realtime service's ceiling on a press with no release
(:meth:`VerbatimTranscriptTracker.caller_hold_expired`). A tap resumes it, with a fresh window. A
new turn or a cancel ends it with nothing taken (:class:`CallerMovedOn`), so a later turn's words
never land in it. A turn the vendor could not transcribe ends it at once: no transcript is coming."""


class CallerMovedOn(Exception):  # noqa: N818 - an event, not an error
    """The caller started a new turn, or cancelled the exchange, while a ``submit_gate_answer``
    call still waited for their transcript: whatever arrives next belongs to the new turn, not to
    this call. A press that never got its release counts as a new turn
    (:meth:`VerbatimTranscriptTracker.caller_hold_expired`)."""


@dataclass(slots=True)
class VerbatimTranscriptTracker:
    """Holds the caller's verbatim transcript for their CURRENT turn, sourced ONLY from a real
    :class:`~pipecat.frames.frames.TranscriptionFrame` the realtime vendor pushed upstream from the
    caller's own ``input_audio_transcription`` — never from anything a model generated — and what
    the session knows about the armed gate's question.

    One instance is shared between :class:`TranscriptCaptureProcessor` (the writer), the realtime
    service (which reports each committed caller turn), and the two brain tools (the readers) for
    the life of one voice session — the same "constructed once, shared by reference" convention
    every other per-session collaborator in this package follows (``PipelineStages`` itself,
    ``VoiceCredentialBinding``, ...).

    :meth:`take` CONSUMES the transcript (returns it and clears the slot) rather than merely
    reading it: a verbatim transcript may resume at most one gate. Leaving it in place after a
    successful resume would let a second, unrelated ``submit_gate_answer`` call — issued by a
    confused or adversarial fast agent — replay the same caller words against a *different* armed
    gate later in the call, which is not what the caller said in response to that later gate at all.

    **Only this turn's words.** A transcript from an earlier turn must never answer the gate: the
    caller who said "yes, book the nine o'clock" and then "hmm, no" must be judged on the second.
    Two things scope the slot to the current turn. Every release that commits a new turn clears it
    (:meth:`turn_committed`, :class:`TranscriptCaptureProcessor`'s ``UserStoppedSpeakingFrame``).
    And the realtime service reports each committed caller turn by the vendor's item id
    (:meth:`caller_turn`); a transcript carrying any other item's id is dropped. The commit alone is
    not enough: a short answer's transcript can land after the caller has already spoken again.
    A press is not a new turn until it commits: a tap commits nothing, and the words before it
    are still the caller's latest (2026-10-09).

    **Which speech was the gate's question.** A gate question reaches the realtime vendor only as a
    brain tool's result, and the tool reports it here (:meth:`gate_asked`, with the gate's
    ``hold_id``). The vendor speaks a result in the response created when it is delivered, and
    delivery waits until nothing is playing (``transport/realtime.py``, point 4) — so the first bot
    speech to START after the report is the one carrying it. Speech already playing when the
    report lands (a wait ack) is not. If that speech reaches
    :class:`~pipecat.frames.frames.BotStoppedSpeakingFrame` with no barge-in, the caller heard the
    action in full, and from then on a barge-in is not reported for that gate (module docstring).
    A different ``hold_id``, or a brain turn that ends with no gate, starts over. Only a question
    that states the action counts: the brain's re-ask wording need not name it.

    **A stall is not the end (2026-10-09).** Pipecat's output transport (1.12,
    ``transports/base_output.py``) reports the bot stopped when it plays the ``TTSStoppedFrame``
    the vendor service pushes at ``response.done``, queued behind the response's audio — and, as a
    fallback, after 3 s with no audio queued. The vendor generates faster than real time, so the
    first is the usual end, after the vendor is done; the fallback fires mid-question when the
    vendor stalls, and used to read as the question's end: the latch opened, and a press over the
    rest of the question answered it. A stop while the vendor is still generating the response
    (``responding``) is a stall. The question plays on when audio resumes, and ends at the next
    stop once the vendor is done. If no audio came after the stall, there is no next stop (the
    transport stops only what is speaking), and it ends when the vendor finishes
    (:meth:`response_done`). Either order ends it, once. A press during the stall's silence still
    cuts the question, since the rest of it is never played.

    ``call_flow`` is the call's recorder: each of the above is a call-flow step
    (``observability/call_flow.py``) — never with the words, and never with the gate's hold id.

    ``replies`` hears the same playback, for what the caller heard of each brain reply
    (``transport/heard.py``); the brain tools tell it about their turns.

    **Saying again what was missed (T-16, #200).** When the path is restored, or the client reports
    its audio interruption ended (:meth:`PlaybackGaps.listen_restored`), ``speak`` is asked to say
    ONE thing again, chosen only once any bot speech still playing has stopped (FR-075): the open
    hold's question if the caller did not hear it (FR-019), else the latest reply if they did not
    hear that (FR-053), else nothing. Never the model: ``speak`` is the realtime service's own
    re-speak, which asks the vendor for the text and nothing else. The question re-spoken is the
    text its first ask handed over (``_question_text``), not a later side reply's. A re-spoken
    question counts as the gate's question playing, so heard in full it opens the gate again, and
    cut it stays unheard: a yes over it is withheld and the question restated (EC-005, INV-004).

    **The confirmation card (2026-10-15).** ``on_gate_asked`` hears every :meth:`gate_asked` report
    after the tracker has taken it in, so the app's card follows the same gate this tracker does
    (``confirm_card.py``).
    """

    call_flow: ConversationRecorder | None = field(default=None, repr=False)
    replies: ReplyPlayback = field(default_factory=ReplyPlayback, repr=False)
    responding: Callable[[], bool] | None = field(default=None, repr=False)
    """Whether the vendor is still generating the response being played (the realtime service's
    ``responding``). ``None`` takes every bot stop as the end of what was said."""
    on_gate_asked: Callable[[dict[str, Any] | None, bool], None] | None = field(
        default=None, repr=False
    )
    """``on_gate_asked(confirm_payload, spoken)``: told each :meth:`gate_asked` report, with the
    same arguments. ``None`` tells nobody."""
    history_recorded: bool = field(default=True, repr=False)
    """Whether this call has a history writer of its own, which records the gate answers the voice
    stage submits: the brain is told so (``X-History-Recorded``) and writes none of them. Off when
    the call has no writer (history off, no client or no session id), or the turn would be written
    by nobody. The pipeline sets it from the writer it was given (`pipeline.py`)."""
    _text: str | None = field(default=None, repr=False)
    _interrupted: bool = field(default=False, repr=False)
    _changed: asyncio.Event = field(default_factory=asyncio.Event, repr=False)
    """Set, and replaced, whenever something a call waiting for its transcript watches changes."""
    _turn: str | None = field(default=None, repr=False)
    """The vendor item id of the caller's latest committed turn, once the service has reported
    one."""
    _turns: int = field(default=0, repr=False)
    """Counts new caller turns and cancels: a call waiting for an earlier turn moves on when it
    changes."""
    _held: bool = field(default=False, repr=False)
    """The caller is holding the push-to-talk control."""
    _pressed_at: float = field(default=0.0, repr=False)
    """When they pressed it (``time.monotonic``)."""
    _failed: bool = field(default=False, repr=False)
    """The vendor could not transcribe the current turn: no transcript is coming for it."""
    _exchange: int = field(default=0, repr=False)
    _gate: str | None = field(default=None, repr=False)
    """The ``hold_id`` of the gate whose question was last handed to the vendor; never logged."""
    _question_due: bool = field(default=False, repr=False)
    _question_playing: bool = field(default=False, repr=False)
    _question_cut: bool = field(default=False, repr=False)
    _stalled: bool = field(default=False, repr=False)
    """The bot stopped mid-question while the vendor was still generating it."""
    _heard: bool = field(default=False, repr=False)
    """``_gate``'s question has played to the end with no barge-in."""
    _gave_up: bool = field(default=False, repr=False)
    """A call stopped waiting for this turn's transcript: one that comes now is late."""
    _words: str | None = field(default=None, repr=False)
    """The current turn's transcript for :meth:`caller_words`: set beside ``_text``, cleared with
    it at each new turn, but never consumed by :meth:`take`."""
    _words_sent: int = field(default=-1, repr=False)
    """The ``_turns`` count of the turn :meth:`caller_words` was last asked about: each turn's words
    go out with its first delegation only."""
    _turn_open: bool = field(default=False, repr=False)
    """The latest thing the caller did was a committed audio turn (:meth:`caller_turn`), not a
    cancel or an expired hold, so a transcript may yet come for it."""
    gaps: PlaybackGaps = field(default_factory=PlaybackGaps, repr=False)
    """T-14 (#198): when the caller could not have heard the bot -- a gap in the media path, or a
    client-reported audio interruption. The runner passes the call's own (the grace window's), so a
    media-down moment reaches this tracker; a tracker built without one sees only interruptions."""
    _question_started_at: float = field(default=0.0, repr=False)
    """When the gate's question began to play (``time.monotonic``)."""
    _heard_span: tuple[float, float] | None = field(default=None, repr=False)
    """When the playback that made ``_heard`` true ran, so a gap opening behind it can take it back
    (the path is declared dead 3 s after the last sign of life, after the question has ended)."""
    speak: Callable[[str, Callable[[], None], Callable[[], None]], bool] | None = field(
        default=None, repr=False
    )
    """T-16 (#200): ``speak(text, on_sent, on_abandoned)`` says ``text`` to the caller again and
    returns whether it was scheduled (the realtime service's ``speak_again``); ``on_abandoned`` runs
    if the caller's next turn overtakes it after ``on_sent`` ran. ``None``: nothing is re-spoken."""
    _speaking: bool = field(default=False, repr=False)
    """Bot speech is playing (between :meth:`bot_started` and :meth:`bot_stopped`). Kept here, not
    read from the llm: the frames may reach this tracker without passing it."""
    _respeak_since: float | None = field(default=None, repr=False)
    """When a restore or an interruption's end asked for a re-speak not yet chosen
    (``time.monotonic``); ``None`` when none is owed."""
    _question_text: str | None = field(default=None, repr=False)
    """What the armed gate's FIRST ask handed to the vendor: what a re-speak of the question says.
    Never logged."""
    _question_turn: str | None = field(default=None, repr=False)
    _question_pending: bool = field(default=False, repr=False)
    """The next reply handed over is the armed gate's first ask (:meth:`gate_asked` just saw a new
    gate), so its text is ``_question_text``."""
    _respeak_expected: tuple[str, str] | None = field(default=None, repr=False)
    """``(turn id, text)`` of the reply whose re-speak is in flight (T-17, #201): what its response
    is compared with. Never logged."""

    def __post_init__(self) -> None:
        if self.replies.call_flow is None and self.call_flow is not None:
            self.replies = ReplyPlayback(call_flow=self.call_flow)
        self.replies.attach(self.gaps)
        self.replies.on_handed = self._reply_handed
        self.gaps.listen(self._gap_opened)
        self.gaps.listen_restored(self._restored)

    def _flow(self, event: str, **fields: Any) -> None:
        if self.call_flow is not None:
            self.call_flow.flow(event, **fields)

    def _wake(self) -> None:
        self._changed.set()
        self._changed = asyncio.Event()

    @property
    def exchange(self) -> int:
        """Counts the exchanges the app has cancelled (:meth:`exchange_cancelled`)."""
        return self._exchange

    @property
    def transcript_failed(self) -> bool:
        """The vendor could not transcribe the current turn (:meth:`caller_transcript_failed`)."""
        return self._failed

    @property
    def speech_stalled(self) -> bool:
        """The bot's speech is stalled mid-play — the gate's question or a brain reply: a press in
        its silence cuts it."""
        return self._stalled or self.replies.stalled

    @property
    def turns(self) -> int:
        """Counts the caller's committed turns, cancels and expired holds
        (:meth:`turn_committed`): what the current turn is."""
        return self._turns

    @property
    def speaking_to_caller(self) -> bool:
        """Bot speech a press would cut now: playing, stalled mid-play, or still being generated,
        with the caller not holding the control (their press has already cut it)."""
        if self._held:
            return False
        generating = self.responding is not None and self.responding()
        return self._speaking or self.speech_stalled or generating

    @property
    def awaiting_answer(self) -> bool:
        """A confirmation question is open: the last brain turn armed a gate and nothing has
        answered or replaced it yet."""
        return self._gate is not None

    @property
    def open_question(self) -> str | None:
        """The open gate's question as it was first handed to the vendor, or ``None`` when no gate
        is open or its question was never handed over. The caller's conversation: never logged."""
        return self._question_text if self._gate is not None else None

    def caller_turn(self, item_id: str) -> None:
        """A caller turn was committed as vendor item ``item_id``: only its transcript may answer
        a gate from now on."""
        self._turn = item_id
        self._failed = False
        self.turn_committed()
        self._turn_open = True

    def caller_pressed(self) -> None:
        """The caller pressed to talk. Until they let go, a call waiting for its transcript takes
        nothing: the press may be a new turn, or only a tap (:meth:`take_when_heard`)."""
        self._held = True
        self._pressed_at = time.monotonic()
        self._wake()

    def caller_released(self) -> None:
        """The caller let go. After a tap, a call waiting for its transcript goes on waiting; a
        release that committed a turn has already moved it on (:meth:`turn_committed`)."""
        self._held = False
        self._wake()

    def turn_committed(self) -> None:
        """A new caller turn is being committed: anything captured so far belongs to an earlier
        turn, and a call still waiting for it moves on."""
        self._text = None
        self._words = None
        self._gave_up = False
        self._turns += 1
        self._wake()

    def exchange_cancelled(self) -> None:
        """The app cancelled the exchange (``push_to_talk_cancel``): the control is up, a call
        still waiting moves on, and a gate question handed over and not yet playing never will
        be — the realtime service drops every result of a cancelled exchange."""
        self._held = False
        self._exchange += 1
        self._question_due = False
        self._turn_open = False
        self.turn_committed()

    def caller_transcript_failed(self, item_id: str, reason: str = "vendor_failed") -> None:
        """The vendor could not transcribe vendor item ``item_id``, for ``reason`` (the realtime
        service's ``TranscriptFailure``). If that is the current caller turn, no transcript is
        coming for it: a call waiting for one stops, and the caller is asked again
        (:func:`register_submit_gate_answer`). The gate stays armed."""
        current = self._turn is None or item_id == self._turn
        logger.info("gate answer: the vendor could not transcribe the caller's turn")
        self._flow("caller_transcript_failed", stale=not current, reason=reason)
        if current:
            self._failed = True
            self._wake()

    def caller_audio(self, audio: CallerAudio) -> None:
        """A released hold's audio measured as ``audio``: logged, numbers only, beside the turn's
        transcript step, so a turn too quiet to transcribe shows as one."""
        self._flow(
            "caller_audio",
            audio_ms=audio.audio_ms,
            level_dbfs=audio.level_dbfs,
            peak_dbfs=audio.peak_dbfs,
            voiced_pct=audio.voiced_pct,
        )

    def record(self, text: str, item_id: str | None = None) -> None:
        """Record a fresh verbatim transcript for the current turn, overwriting whatever is held.

        A NEW final transcript always wins over the previous one: the previous transcript, if any,
        was never consumed (it may have been for a turn with nothing armed to resume, e.g. no gate
        was pending), and only the caller's most recent own words can answer the gate that is
        armed now. One for an earlier turn's vendor item is dropped (see the class docstring).
        """
        # A word count beside the character count: with the hold's ``caller_audio`` it shows a
        # transcript far shorter than what was said (2026-10-15: 19.9s of speech came back as
        # three characters).
        # Not ``words``: ``ConversationRecorder.flow`` takes that as the step's text.
        word_count = len(text.split())
        if item_id is not None and self._turn is not None and item_id != self._turn:
            logger.info("gate answer: dropping a transcript from an earlier caller turn")
            self._flow(
                "caller_transcript",
                chars=len(text),
                word_count=word_count,
                stale=True,
                late=False,
            )
            return
        self._flow(
            "caller_transcript",
            chars=len(text),
            word_count=word_count,
            stale=False,
            late=self._gave_up,
        )
        self._text = text
        self._words = text
        self._wake()

    def mark_interrupted(self) -> None:
        """Record that a barge-in cut off the agent WHILE IT WAS SPEAKING (FR-017).

        The NEXT ``submit_gate_answer`` call reports this to the brain (as
        ``BrainBridge.iter_turn(previous_turn_interrupted=True)``), which is what makes
        ``api/__init__.py``'s existing ``_must_restate_gate`` re-state an unheard gate instead of
        answering it from an utterance that only exists because it interrupted the restatement.

        Callers of this method (:class:`TranscriptCaptureProcessor`) are responsible for calling it
        ONLY while the agent's own audio was actually playing — see that class's own docstring for
        why an unconditional call here would be wrong: ``turn_signal.py`` broadcasts
        :class:`~pipecat.frames.frames.InterruptionFrame` on EVERY push-to-talk press, including
        the ordinary case where nothing was playing to interrupt.
        """
        self._interrupted = True
        self.replies.interrupted()
        if self._question_playing:
            if not self._question_cut:
                self._flow("gate_question_cut")
            self._question_cut = True

    def restore_interruption(self) -> None:
        """Keep a barge-in :meth:`take` reported for the next answer, when nothing reached the
        brain this time."""
        self._interrupted = True

    def gate_asked(self, confirm_payload: dict[str, Any] | None, *, spoken: bool = True) -> None:
        """A brain turn's result is about to be handed to the vendor: ``confirm_payload`` is the
        gate it asks about, or ``None`` when the turn left no gate armed. ``spoken=False``: the
        result belongs to an exchange the app has since cancelled, so it is never said."""
        hold_id = confirm_payload.get("hold_id") if confirm_payload is not None else None
        gate = str(hold_id) if hold_id else None
        new_gate = gate is None or gate != self._gate
        if new_gate:
            self._gate = gate
            self._heard = False
            self._heard_span = None
            self._question_text = None
            self._question_turn = None
        self._question_due = (
            spoken
            and gate is not None
            and confirm_payload is not None
            and gate_question_states_action(confirm_payload)
        )
        # T-16: a new gate's first ask is what is said again if the caller misses it -- never a
        # later reply that merely carries the question along (a side answer, a re-ask).
        self._question_pending = new_gate and self._question_due
        if gate is not None:
            self._flow("gate_asked", new_gate=new_gate, states_action=self._question_due)
        if self.on_gate_asked is not None:
            self.on_gate_asked(confirm_payload, spoken)

    def bot_started(self) -> None:
        """Bot speech began: the gate's question, if one was handed over since the last began, or
        the rest of a stalled one."""
        self.replies.bot_started()
        self._speaking = True
        self._stalled = False
        if self._question_due:
            self._question_due = False
            self._question_playing = True
            self._question_cut = False
            self._question_started_at = time.monotonic()

    def bot_stopped(self) -> None:
        """Bot speech ended: a question that played this far uncut was heard in full, unless the
        vendor is still generating it (class docstring). The replies it carried, likewise."""
        self._speaking = False
        stalled = self.responding is not None and self.responding()
        self.replies.bot_stopped(stalled=stalled)
        if self._question_playing:
            if stalled:
                if not self._stalled:
                    self._stalled = True
                    logger.info("gate answer: the gate's question stalled mid-play")
                    self._flow("gate_question_stalled")
                return
            self._question_ended()
        # T-16 (FR-075): a restore that landed over this speech is acted on now it has stopped.
        self._respeak_if_ready()

    def response_done(self) -> None:
        """The vendor finished a response: a question, or replies, stalled until now ended at the
        stall."""
        self.replies.response_done()
        if self._stalled:
            self._stalled = False
            self._question_ended()
        self._respeak_if_ready()

    def audio_interruption(self, *, began: bool) -> None:
        """The client reported its audio interrupted (``began``) or back (T-14, FR-042): speech
        playing in between is not heard (:class:`~concierge.transport.heard.PlaybackGaps`)."""
        self.gaps.interruption(began)

    def _reply_handed(self, turn_id: str, text: str) -> None:
        """A brain turn's reply, ``text``, was handed to the vendor (T-16): the first ask of a new
        gate keeps its text, for a re-speak of the question."""
        if self._question_pending:
            self._question_pending = False
            self._question_text = text
            self._question_turn = turn_id

    def _restored(self) -> None:
        """The path was restored, or the client's audio interruption ended (T-16): the caller can
        hear again, so what they missed is said once (FR-054). What, is chosen only when no bot
        speech is playing (:meth:`_respeak_if_ready`, FR-075)."""
        if self.speak is None:
            return
        self._respeak_since = time.monotonic()
        self._respeak_if_ready()

    def _respeak_if_ready(self) -> None:
        since = self._respeak_since
        if since is None or self.speak is None:
            return
        if time.monotonic() - since > _RESPEAK_OWED_SECONDS:
            self._respeak_since = None  # nothing played since; a late stop is not this restore's
            return
        # Still playing, stalled, or a handed-over reply about to play: what the caller heard is not
        # settled yet, so nothing is chosen now.
        if (
            self._speaking
            or self.speech_stalled
            or self._question_due
            or self.replies.awaiting_speech
        ):
            return
        self._respeak_since = None
        chosen = self._choose_respeak()
        if chosen is None:
            return
        kind, turn_id, text = chosen

        def sent() -> None:
            # Just before the request goes out: the speech that starts after this is the re-speak.
            if kind == "question":
                self._question_due = True
            if turn_id is not None:
                self.replies.respeaking(turn_id)
            self._respeak_expected = (turn_id, text) if kind == "reply" and turn_id else None

        def abandoned() -> None:
            # The caller's next turn overtook the re-speak before it played: take back what
            # `sent` expected, so the next speech is not taken for this one.
            self._respeak_expected = None
            if kind == "question":
                self._question_due = False
            if turn_id is not None:
                self.replies.respeak_abandoned(turn_id)

        try:
            scheduled = self.speak(text, sent, abandoned)
        except Exception as exc:
            logger.warning("gate answer: re-speak failed (%s)", type(exc).__name__)
            return
        logger.info(
            "gate answer: re-speak of the %s %s (%d chars)",
            kind,
            "scheduled" if scheduled else "not scheduled",
            len(text),
        )

    def response_transcript(self, transcript: str, respeak: bool) -> None:
        """The vendor finished a response of its own (T-17, #201). A first delivery's transcript
        is the reply's recorded spoken text. A re-spoken reply's is compared with the text it was
        asked to say, and recorded once as ``reply_respoken``: ids, counts and whether it differed
        -- never either text (FR-064, FR-080; ``flow`` would print a short one passed as a field)."""
        if not respeak:
            self.replies.spoken(transcript)
            return
        expected, self._respeak_expected = self._respeak_expected, None
        if expected is None:
            return
        turn_id, text = expected
        self._flow(
            "reply_respoken",
            turn_id=turn_id,
            expected_chars=len(text),
            spoken_chars=len(transcript),
            transcript_mismatch=transcript.strip() != text.strip(),
        )

    def _choose_respeak(self) -> tuple[str, str | None, str] | None:
        """``(kind, turn id, text)`` of the one thing to say again: the open hold's question if the
        caller did not hear it (FR-019), else the latest reply they did not hear (FR-053)."""
        if self._gate is not None and self._question_text and not self._heard:
            return "question", self._question_turn, self._question_text
        latest = self.replies.latest_unheard()
        if latest is not None:
            return "reply", latest[0], latest[1]
        return None

    def _gap_opened(self, start: float) -> None:
        """A gap or interruption begins at ``start``. A question that ended after it, and was taken
        as heard in full, was not (T-14, FR-018): the next answer is withheld like a barge-in's.
        INV-004: a yes to a question the caller did not hear never commits."""
        span = self._heard_span
        if self._heard and span is not None and span[1] > start:
            self._heard = False
            self._heard_span = None
            self._interrupted = True
            self._flow("gate_question_unheard", when="after")

    def _question_ended(self) -> None:
        self._question_playing = False
        ended = time.monotonic()
        if self.gaps.first_overlap(self._question_started_at, ended) is not None:
            # T-14 (FR-018, INV-004): played in part over a gap or an interruption -- not heard,
            # whatever way it ended. Unless the caller already heard this gate's question in full.
            if not self._heard:
                self._interrupted = True
                self._flow("gate_question_unheard", when="during")
            return
        if not self._question_cut and not self._heard:
            self._heard = True
            self._heard_span = (self._question_started_at, ended)
            logger.info("gate answer: the gate's question was heard in full")
            self._flow("gate_heard_in_full")

    def take(self) -> tuple[str | None, bool]:
        """Consume and return ``(verbatim_text, previous_turn_interrupted)``, clearing both.

        A barge-in is not reported once the armed gate's question was heard in full (module
        docstring)."""
        if self._interrupted and self._heard:
            self._flow("restate_waived", reason="gate_heard_in_full")
        text, interrupted = self._text, self._interrupted and not self._heard
        self._text = None
        self._interrupted = False
        return text, interrupted

    async def take_when_heard(self, wait_seconds: float) -> tuple[str | None, bool]:
        """:meth:`take`, after waiting for this turn's transcript if it has not arrived yet: up to
        ``wait_seconds`` once the caller lets go, however long they hold the control meanwhile.

        A press may be a new turn or only a tap, and which is not known until the release, so
        nothing is taken while the control is held. After a tap the wait goes on, a fresh
        ``wait_seconds``. A release that commits a new turn, or a cancel, raises
        :class:`CallerMovedOn`, taking nothing: the new turn's words are left for its own call, and
        a barge-in for its answer. So does a press the realtime service lets go of without its
        release (:meth:`caller_hold_expired`). A turn the vendor could not transcribe ends the wait
        at once, with nothing to take."""
        turns = self._turns
        started = time.monotonic()
        waited = False
        while self._held or (self._text is None and not self._failed):
            waited = True
            changed = self._changed
            timed_out = False
            try:
                await asyncio.wait_for(changed.wait(), timeout=None if self._held else wait_seconds)
            except TimeoutError:
                timed_out = True
            if self._turns != turns:
                raise CallerMovedOn
            if timed_out and not self._held and self._text is None and not self._failed:
                self._gave_up = True
                break
        if waited and self._text is not None:
            logger.info(
                "gate answer: the caller's transcript arrived %.2fs after the call",
                time.monotonic() - started,
            )
        return self.take()

    def caller_hold_expired(self) -> None:
        """The realtime service let go of a press whose release never came (its
        ``_HELD_PRESS_SECONDS``, 2026-10-10). A press held that long was never a tap, so it is
        taken as the new turn it almost certainly was: a call waiting for its transcript moves on
        with nothing confirmed and the gate still armed, and the call flow records
        ``caller_hold_expired``. Never as a release back into the wait: the earlier words would
        answer the gate while the caller may be taking them back."""
        if not self._held:
            return
        held_ms = round((time.monotonic() - self._pressed_at) * 1000)
        logger.info(
            "gate answer: no release %dms after the press; taking it as a new turn", held_ms
        )
        self._flow("caller_hold_expired", held_ms=held_ms)
        self._held = False
        self._turn_open = False
        self.turn_committed()

    async def caller_words(self, wait_seconds: float | None = None) -> str | None:
        """The caller's own words for the turn an ``ask_the_concierge`` delegation came from, for
        the brain to read beside the agent's wording of them (P12), or ``None``: the agent's
        wording then goes alone, exactly as before.

        On 2026-10-09 the caller said "haircut next week near Brisbane" and the agent delegated
        "search for a hair cut near where the caller is": the date was lost before the brain ever
        saw the turn. These are the same verbatim transcript a gate answer uses (the class
        docstring), scoped to the current turn the same way.

        **Read, never consumed**: :meth:`take` still finds them for a gate answer, which this
        leaves exactly as it was. **Once per turn**: the first delegation of a turn carries them;
        a second in the same turn is the agent's own follow-up, and goes alone.

        **A short, bounded wait.** The agent can delegate before the vendor's transcript lands, as
        it can answer a gate first (#169, #170), so this waits up to ``wait_seconds``
        (``_TRANSCRIPT_WAIT_SECONDS`` when omitted, read at call time). It never waits for a turn
        with nothing coming: no committed caller turn yet, a cancel or an expired hold since the
        last one, or a turn the vendor could not transcribe. A new caller turn during the wait ends
        it with nothing: whatever comes now belongs to that turn."""
        wait = _TRANSCRIPT_WAIT_SECONDS if wait_seconds is None else wait_seconds
        turns = self._turns
        if self._turn is None or not self._turn_open or self._words_sent == turns:
            return None
        # Claimed now, not on success: a second delegation in this turn — concurrent, or after this
        # one gave up — goes at once as the agent's words, never waiting for the same transcript.
        self._words_sent = turns
        deadline = time.monotonic() + wait
        while self._words is None and not self._failed:
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                self._gave_up = True
                return None
            changed = self._changed
            try:
                await asyncio.wait_for(changed.wait(), timeout=remaining)
            except TimeoutError:
                pass
            if self._turns != turns:
                return None
        return self._words


class TranscriptCaptureProcessor(FrameProcessor):
    """Records every caller :class:`~pipecat.frames.frames.TranscriptionFrame` into a
    :class:`VerbatimTranscriptTracker` as it passes through, and never alters, drops, or delays a
    single frame in either direction.

    Placement is load-bearing, not incidental: the realtime vendor service
    (``OpenAIRealtimeLLMService.handle_evt_input_audio_transcription_completed``) pushes
    ``TranscriptionFrame`` **UPSTREAM** (``FrameDirection.UPSTREAM``) — a fact verified against the
    installed package, not assumed — so this processor must sit somewhere upstream of
    ``realtime_llm`` in the assembled :class:`~pipecat.pipeline.pipeline.Pipeline` for the frame to
    ever reach it at all. It is not enough to sit ANYWHERE upstream, though: when the delegation
    context pair (``realtime-voice-front`` #98) is also wired in, its user-side aggregator
    (``LLMUserAggregator``) sits between ``turn_signal`` and ``realtime_llm`` and CONSUMES every
    ``TranscriptionFrame`` it sees rather than forwarding it upstream — verified against the
    installed package's own ``_handle_transcription`` branch. This processor must therefore sit
    IMMEDIATELY before ``realtime_llm`` (downstream of that aggregator, when present), the one
    position that observes the frame before anything else can consume it.
    :func:`~concierge.transport.pipeline.build_pipeline` places this exactly there.

    **An :class:`~pipecat.frames.frames.InterruptionFrame` alone does NOT mean the restatement was
    unheard.** ``turn_signal.py``'s ``broadcast_interruption()`` fires on EVERY push-to-talk press,
    UNCONDITIONALLY, "even when nothing is playing (a no-op)" — its own module docstring says so.
    Marking every press as an interruption would make ``previous_turn_interrupted`` true on
    essentially every caller turn (the caller must press to talk before answering ANYTHING), which
    would make FR-017's re-statement fire constantly rather than only for a genuine barge-in. So
    this processor also tracks whether the agent's own audio was actually playing, via
    :class:`~pipecat.frames.frames.BotStartedSpeakingFrame`/
    :class:`~pipecat.frames.frames.BotStoppedSpeakingFrame` — pushed BOTH directions by
    ``BaseOutputTransport`` (verified against the installed package,
    ``transports/base_output.py``) — and calls :meth:`VerbatimTranscriptTracker.mark_interrupted`
    only when an :class:`~pipecat.frames.frames.InterruptionFrame` arrives while that state says the
    agent was mid-speech. ``OpenAIRealtimeLLMService.process_frame`` forwards every frame type it
    does not itself terminate (verified against the installed package: its own handler branches all
    fall through to one unconditional ``push_frame`` call), so both frame types reach this
    processor from downstream, travelling upstream, exactly as ``InterruptionFrame`` and
    ``TranscriptionFrame`` do.

    The same frames tell the tracker the rest of what it needs (its docstring): when bot speech
    starts and stops, which vendor item a transcript belongs to, when the control goes down and
    comes up (the push-to-talk client messages), and whether that release committed a new caller
    turn (``UserStoppedSpeakingFrame``) or the exchange was cancelled (``PushToTalkCancelFrame``).
    """

    def __init__(self, tracker: VerbatimTranscriptTracker, **kwargs: object) -> None:
        super().__init__(**kwargs)  # type: ignore[arg-type]
        self._tracker = tracker
        self._agent_speaking = False

    async def process_frame(self, frame: Frame, direction: FrameDirection) -> None:
        await super().process_frame(frame, direction)

        if isinstance(frame, TranscriptionFrame):
            # The vendor's event rides on the frame; its item id says which caller turn it is.
            self._tracker.record(frame.text, getattr(frame.result, "item_id", None))
            await self.push_frame(frame, direction)
            return

        if isinstance(frame, BotStartedSpeakingFrame):
            if not self._agent_speaking:
                self._tracker.bot_started()
            self._agent_speaking = True
            await self.push_frame(frame, direction)
            return

        if isinstance(frame, BotStoppedSpeakingFrame):
            if self._agent_speaking:
                self._tracker.bot_stopped()
            self._agent_speaking = False
            await self.push_frame(frame, direction)
            return

        if isinstance(frame, InterruptionFrame):
            # A press in the silence of a stalled question or reply cuts it as surely as one over
            # its audio: the rest of it is never played.
            if self._agent_speaking or self._tracker.speech_stalled:
                self._tracker.mark_interrupted()
            await self.push_frame(frame, direction)
            return

        if isinstance(frame, UserStoppedSpeakingFrame):
            # Only a release that commits a turn emits one (`turn_signal.py`): a tap does not.
            self._tracker.turn_committed()
        elif isinstance(frame, PushToTalkCancelFrame):
            self._tracker.exchange_cancelled()
        elif isinstance(frame, RTVIClientMessageFrame):
            if frame.type == RTVI_CLIENT_PUSH_TO_TALK_START_TYPE:
                self._tracker.caller_pressed()
            elif frame.type == RTVI_CLIENT_PUSH_TO_TALK_STOP_TYPE:
                self._tracker.caller_released()
            elif frame.type == RTVI_CLIENT_AUDIO_INTERRUPTION_TYPE:
                # T-14 (FR-042). Only a well-formed state counts; anything else is ignored.
                state = frame.data.get("state") if isinstance(frame.data, dict) else None
                if state in ("began", "ended"):
                    self._tracker.audio_interruption(began=state == "began")

        await self.push_frame(frame, direction)


GATE_ANSWER_SCHEMA = FunctionSchema(
    name=GATE_ANSWER_TOOL_NAME,
    description=(
        "Submit the caller's answer to a confirmation you just read aloud (a booking, "
        "cancellation, or other action awaiting yes/no). Call this the moment the caller responds "
        "to that confirmation — pass their words back unchanged, in their own language, never your "
        "own summary or a true/false judgment of what they meant. Only call this while a "
        "confirmation is pending. "
        "The reply you are given back is already the exact words to say: speak it back verbatim, "
        "word for word — never paraphrase, summarise, or reword the business name, the day and "
        "time, or the price it contains. Never read out a card number or any payment detail, "
        "even if one were ever present in a result."
    ),
    properties={
        "answer": {
            "type": "string",
            "description": (
                "The caller's answer, exactly as they said it — their own words, verbatim. Never "
                "paraphrase, summarize, or reduce it to yes/no yourself; forward precisely what "
                "was said so the real system can judge whether it is a clear yes."
            ),
        }
    },
    required=["answer"],
)
"""FR-016/T-024: the declared parameter is a STRING, never a boolean. A boolean would let the model
itself decide what "yes" means — exactly the authority this design withholds from it (the brain's
own gate-resume classifier, ``brain/graph.py:322``, is the sole judge of what an answer means, and
it only ever runs inside the brain). No ``handler=`` attached here for the same reason
``delegation.py`` leaves its own schema bare: :func:`register_submit_gate_answer` calls
``register_function`` directly so the handler can be given per-session collaborators (the bridge,
the credential, the verbatim tracker) the ``FunctionSchema.handler`` auto-registration path has no
way to inject."""


async def _take_verbatim(
    tracker: VerbatimTranscriptTracker, claimed_answer: str
) -> tuple[str | None, bool]:
    """Consume ``(verbatim_text, previous_turn_interrupted)`` from ``tracker`` (INV-003, T-032).

    ``verbatim_text`` is what the gate is resumed from — never ``claimed_answer``. The model's own
    argument is only compared, so a paraphrase is visible in the log; it decides nothing. An exact
    match used to be required, and a speech-to-speech model paraphrases on nearly every turn
    ("yes, please book it" for the caller's "yeah go on"), so a clear yes was refused rather than
    judged by ``classify_confirmation``, which already fails closed on anything unclear.
    A transcript still on its way is waited for, up to :data:`_TRANSCRIPT_WAIT_SECONDS`, unless
    the caller starts a new turn first (:class:`CallerMovedOn` propagates).
    ``None`` means none came for this turn, or the vendor could not transcribe it: there are no
    caller words to resume from, so the caller is asked again.
    """
    verbatim, interrupted = await tracker.take_when_heard(_TRANSCRIPT_WAIT_SECONDS)
    if verbatim is None:
        if interrupted:
            # Nothing reaches the brain this turn, so the barge-in must still count for the next
            # answer: otherwise the restatement it cut off would be skipped (FR-017). `take` has
            # already dropped it if the gate's question was heard in full.
            tracker.restore_interruption()
        return None, interrupted
    if claimed_answer.strip().lower() != verbatim.strip().lower():
        # Never the text itself: transcripts stay out of app logs.
        logger.info(
            "gate answer: the model's wording differs from the caller's; using the caller's"
        )
    return verbatim, interrupted


async def _run_gate_answer(
    *,
    bridge: BrainBridge,
    session_id: str,
    bearer_token: str,
    verbatim_answer: str | None = None,
    previous_turn_interrupted: bool,
    user_location: tuple[float, float] | None,
    location_accuracy_m: float | None = None,
    location_status: str | None = None,
    caller_timezone: str | None = None,
    tracker: VerbatimTranscriptTracker | None = None,
    tool_call_id: str | None = None,
    turn_id: str | None = None,
    replies_heard: dict[str, int] | None = None,
    a2ui_action: dict[str, Any] | None = None,
    history_recorded: bool = True,
) -> str:
    """Submit the caller's verbatim answer as an ordinary spoken turn (see this module's docstring
    for why ``message=``, never ``confirm=``) and return the brain's assembled reply text, or raise
    :class:`~concierge.transport.bridge.StreamDropped` on a mid-turn failure. ``tracker`` is told
    which gate, if any, the reply asks about (:meth:`VerbatimTranscriptTracker.gate_asked`), and
    its ``replies`` the reply's text (``transport/heard.py``): the turn is ``turn_id``, and
    ``replies_heard`` reports what the caller heard of earlier ones.

    ``a2ui_action`` instead of ``verbatim_answer`` submits a tap on a card, the A2UI action as the
    app sent it — ``ChatRequest.a2ui_action``, the text client's tap (``confirm_card.py``). The
    brain alone decides whether it answers the gate. Exactly one of the two is given.
    """
    pieces: list[str] = []
    gate: dict[str, Any] | None = None
    exchange = tracker.exchange if tracker is not None else 0
    # A spoken answer's call is the one it always was; a tapped card's carries the action alone.
    answer: dict[str, Any] = (
        {"message": verbatim_answer} if a2ui_action is None else {"a2ui_action": a2ui_action}
    )
    async for event in bridge.iter_turn(
        session_id,
        bearer_token=bearer_token,
        **answer,
        user_location=user_location,
        caller_timezone=caller_timezone,
        location_accuracy_m=location_accuracy_m,
        location_status=location_status,
        previous_turn_interrupted=previous_turn_interrupted,
        # The realtime path greets for itself, as a delegation's turn says (``delegation.py``).
        voice_greeted=True,
        # Not delegated (this answer may carry consent), so the brain is told another way that
        # the voice stage writes this turn's history: it does not write it a second time (#270).
        # Only when the call has such a writer: with none, the brain is left to write it.
        history_recorded=history_recorded,
        **followed(
            tracker.call_flow if tracker else None,
            turn_id=turn_id,
            tool_call_id=tool_call_id,
            replies_heard=replies_heard,
        ),
    ):
        append_turn_event_text(pieces, event)
        if event.type is EventType.TOKEN and tracker is not None and turn_id is not None:
            tracker.replies.received(turn_id, event.data.get("text", ""))
        if event.type is EventType.CONFIRM:
            gate = event.data
    if tracker is not None:
        # Cancelled meanwhile, the result is never said (`realtime.py`, point 1).
        tracker.gate_asked(gate, spoken=tracker.exchange == exchange)
    return "".join(pieces).strip()


async def resume_gate(
    *,
    bridge: BrainBridge,
    session_id: str,
    bearer_token: str,
    tracker: VerbatimTranscriptTracker,
    user_location: tuple[float, float] | None,
    verbatim_answer: str | None = None,
    a2ui_action: dict[str, Any] | None = None,
    previous_turn_interrupted: bool = False,
    location_accuracy_m: float | None = None,
    location_status: str | None = None,
    caller_timezone: str | None = None,
    tool_call_id: str | None = None,
    what: str = "gate answer",
) -> tuple[str, str]:
    """Resume the armed gate with the caller's answer, and return ``(text, outcome)``: what the
    caller is to hear, and the outcome for the call flow (``ok``, ``empty``, ``unauthorized``,
    ``busy`` or ``dropped``).

    The answer is the caller's verbatim words (``verbatim_answer``, :func:`register_submit_gate_answer`)
    or a tap on a card (``a2ui_action``, ``confirm_card.py``) — one turn either way, with the
    same headers, call-flow ids and reply tracking (``transport/heard.py``). Refusals are not
    outages: they map to the same fixed lines ``ask_the_concierge`` speaks for them (R11), and a
    dropped stream or an empty reply to the recovery line, never a guess at what the brain said.
    ``what`` names the path in log lines. A cancellation propagates, the reply marked never spoken.
    """
    replies = tracker.replies
    turn_id = uuid.uuid4().hex
    replies_heard = replies.reports()
    replies.begun(turn_id)
    try:
        result_text = await _run_gate_answer(
            bridge=bridge,
            session_id=session_id,
            bearer_token=bearer_token,
            verbatim_answer=verbatim_answer,
            a2ui_action=a2ui_action,
            previous_turn_interrupted=previous_turn_interrupted,
            user_location=user_location,
            location_accuracy_m=location_accuracy_m,
            location_status=location_status,
            caller_timezone=caller_timezone,
            tracker=tracker,
            tool_call_id=tool_call_id,
            turn_id=turn_id,
            replies_heard=replies_heard,
            history_recorded=tracker.history_recorded,
        )
    except BrainUnauthorized as refused:
        logger.warning(
            "%s refused the caller's credential (status=%d) for session_id=%r",
            what,
            refused.status,
            session_id,
        )
        replies.never_spoken(turn_id)
        replies.restore(replies_heard)
        return DELEGATION_SIGN_IN_MESSAGE, "unauthorized"
    except BrainBusy:
        logger.warning("%s turned away as busy (429) for session_id=%r", what, session_id)
        replies.never_spoken(turn_id)
        replies.restore(replies_heard)
        return DELEGATION_BUSY_MESSAGE, "busy"
    except StreamDropped as dropped:
        cause = dropped.__cause__
        logger.warning(
            "%s stream dropped mid-turn for session_id=%r cause=%s",
            what,
            session_id,
            f"{type(cause).__name__}: {cause}" if cause is not None else "stream ended early",
        )
        replies.never_spoken(turn_id)
        replies.restore(replies_heard)
        return DEFAULT_GATE_ANSWER_RECOVERY_MESSAGE, "dropped"
    except asyncio.CancelledError:
        replies.never_spoken(turn_id)
        replies.restore(replies_heard)
        raise

    outcome = "ok"
    if not result_text:
        result_text = DEFAULT_GATE_ANSWER_RECOVERY_MESSAGE
        outcome = "empty"
    # The text is kept: a reply the caller misses is said again from it, with no model call
    # (T-16). The hold question's re-speak is the text of the turn that first asked it.
    replies.handed_over(turn_id, result_text)
    return result_text, outcome


def _build_gate_answer_handler(
    *,
    bridge: BrainBridge,
    session_id: BrainSessionId,
    credential: VoiceCredentialBinding,
    tracker: VerbatimTranscriptTracker,
    user_location: tuple[float, float] | None,
    location_accuracy_m: float | None = None,
    location_status: str | None = None,
    caller_timezone: str | None = None,
    card: ConfirmCardProcessor | None = None,
) -> Any:
    async def tapped(
        params: FunctionCallParams, tool_call_id: str | None, flow: ConversationRecorder | None
    ) -> str:
        """The caller answered on the confirmation card instead: a quiet note, never a resume."""
        logger.info("gate answer: the caller answered on the confirmation card; not passed on")
        if flow is not None:
            flow.flow("gate_answer", outcome="tapped")
        deliver_quietly = getattr(params.llm, "deliver_quietly", None)
        if deliver_quietly is not None and tool_call_id is not None:
            deliver_quietly(tool_call_id)
        await params.result_callback(
            GATE_ANSWER_TAPPED_RESULT, properties=result_properties(params.llm)
        )
        return "tapped"

    async def handler(params: FunctionCallParams) -> None:
        flow = tracker.call_flow
        tool_call_id = getattr(params, "tool_call_id", None)
        started = time.monotonic()
        outcome = "cancelled"
        if flow is not None:
            flow.flow("tool_start", tool=GATE_ANSWER_TOOL_NAME, tool_call_id=tool_call_id)
        try:
            outcome = await _answer(params, tool_call_id, flow)
        finally:
            if flow is not None:
                flow.flow(
                    "tool_end",
                    tool=GATE_ANSWER_TOOL_NAME,
                    tool_call_id=tool_call_id,
                    duration_ms=round((time.monotonic() - started) * 1000),
                    outcome=outcome,
                )

    async def _answer(
        params: FunctionCallParams, tool_call_id: str | None, flow: ConversationRecorder | None
    ) -> str:
        """Answer one call; returns its outcome for the call flow."""
        claimed_answer = str(params.arguments.get("answer", ""))

        # 2026-10-15: the caller answered on the confirmation card since this turn of theirs, or a
        # tap's resume is still running. One hold is resumed once: these words never reach the
        # gate, and the card's reply is the only thing said.
        if card is not None and (card.tap_in_flight or card.tapped_this_turn):
            return await tapped(params, tool_call_id, flow)

        # T-023/T-032/INV-003: only the caller's own transcript reaches the gate; the model's
        # `answer` is never forwarded. No transcript means no caller words to resume from, so ask
        # again and leave the gate armed — never raise: a raising handler leaves the tool call for
        # Pipecat to settle, and the caller hears nothing until it does.
        waiting_since = time.monotonic()
        try:
            verbatim_answer, previous_turn_interrupted = await _take_verbatim(
                tracker, claimed_answer
            )
        except CallerMovedOn:
            logger.info("gate answer: the caller moved on before their transcript came")
            if flow is not None:
                flow.flow(
                    "gate_answer",
                    outcome="moved_on",
                    waited_ms=round((time.monotonic() - waiting_since) * 1000),
                )
            # A note for the agent, never a response of its own (GATE_ANSWER_MOVED_ON_RESULT).
            deliver_quietly = getattr(params.llm, "deliver_quietly", None)
            if deliver_quietly is not None and tool_call_id is not None:
                deliver_quietly(tool_call_id)
            await params.result_callback(
                GATE_ANSWER_MOVED_ON_RESULT, properties=result_properties(params.llm)
            )
            return "moved_on"
        waited_ms = round((time.monotonic() - waiting_since) * 1000)
        if card is not None and card.tapped_this_turn:
            # A tap while this call waited for the transcript.
            if previous_turn_interrupted:
                # Nothing of this call reached the brain: the barge-in still counts (FR-017).
                tracker.restore_interruption()
            return await tapped(params, tool_call_id, flow)
        if verbatim_answer is None:
            outcome = "transcription_failed" if tracker.transcript_failed else "no_transcript"
            logger.info(
                "gate answer: no caller transcript for this turn (%s); asking again", outcome
            )
            if flow is not None:
                flow.flow(
                    "gate_answer",
                    outcome=outcome,
                    previous_turn_interrupted=previous_turn_interrupted,
                    waited_ms=waited_ms,
                )
            # The card is the way past a transcript that will not come (2026-10-15) and a tap on it
            # still answers the gate, but no line says so: the caller is asked for the spoken
            # answer again either way (voice-gateway-relay-only D1).
            unheard = (
                GATE_ANSWER_UNHEARD_ON_SCREEN_MESSAGE
                if card is not None and card.on_screen
                else DEFAULT_GATE_ANSWER_UNHEARD_MESSAGE
            )
            await params.result_callback(unheard, properties=result_properties(params.llm))
            return outcome

        try:
            bearer_token = credential.bearer_token()
        except CredentialExpired:
            if flow is not None:
                flow.flow("gate_answer", outcome="credential_expired", waited_ms=waited_ms)
            # Not an outage: the caller has to reopen or sign back in, as `ask_the_concierge`
            # tells them (R11).
            await params.result_callback(
                DELEGATION_SIGN_IN_MESSAGE, properties=result_properties(params.llm)
            )
            return "credential_expired"

        if flow is not None:
            flow.flow(
                "gate_answer",
                outcome="submitted",
                previous_turn_interrupted=previous_turn_interrupted,
                waited_ms=waited_ms,
                paraphrased=claimed_answer.strip().lower() != verbatim_answer.strip().lower(),
            )
        # Claimed with no await since the checks above: a tap from now on is turned away, so the
        # gate is resumed once (`confirm_card.py`).
        if card is not None:
            card.words_submitted()
        try:
            result_text, outcome = await resume_gate(
                bridge=bridge,
                session_id=current_session_id(session_id),
                bearer_token=bearer_token,
                tracker=tracker,
                verbatim_answer=verbatim_answer,
                previous_turn_interrupted=previous_turn_interrupted,
                user_location=user_location,
                location_accuracy_m=location_accuracy_m,
                location_status=location_status,
                caller_timezone=caller_timezone,
                tool_call_id=tool_call_id,
            )
        finally:
            if card is not None:
                card.words_settled()
        # Delivered by the realtime service itself, as `ask_the_concierge`'s result is
        # (`delegation.py`'s module docstring).
        await params.result_callback(result_text, properties=result_properties(params.llm))
        return outcome

    return handler


def register_submit_gate_answer(
    llm: LLMService[Any],
    *,
    bridge: BrainBridge,
    session_id: BrainSessionId,
    credential: VoiceCredentialBinding,
    tracker: VerbatimTranscriptTracker,
    user_location: tuple[float, float] | None = None,
    location_accuracy_m: float | None = None,
    location_status: str | None = None,
    caller_timezone: str | None = None,
    card: ConfirmCardProcessor | None = None,
) -> None:
    """Register :data:`GATE_ANSWER_TOOL_NAME` on ``llm`` (FR-015).

    Registered ``cancel_on_interruption=False`` (2026-10-09). Left at ``register_function``'s
    default, which is True, every interruption cancelled a running call — and every push-to-talk
    press is one (``turn_signal.py``). A caller who pressed again while their "yes" was still on its
    way to the brain dropped it: the transcript wait ended unanswered, or the resume was cut off
    mid-flight, leaving the brain's interrupt in an ambiguous state. A resume now runs to the end
    and its result is spoken at the next safe moment, as a delegation's is (``realtime.py``, point
    4). Pipecat would advertise a ``cancel_`` tool for it as for any asynchronous tool; the realtime
    service withholds that one, since the model cancelling a resume is the same hazard.

    ``card`` is the session's confirmation card (``confirm_card.py``). An answer the caller gave on
    it first is never resumed again from their words (:data:`GATE_ANSWER_TAPPED_RESULT`), and one
    in flight from their words turns a tap away. An app that reported the card on its screen
    gets its own ask-again line when no transcript came
    (:data:`GATE_ANSWER_UNHEARD_ON_SCREEN_MESSAGE`), which names no card either.
    ``None``: no card, and the tool behaves exactly as it did before there was one.
    """
    handler = _build_gate_answer_handler(
        bridge=bridge,
        session_id=session_id,
        credential=credential,
        tracker=tracker,
        user_location=user_location,
        location_accuracy_m=location_accuracy_m,
        location_status=location_status,
        caller_timezone=caller_timezone,
        card=card,
    )
    llm.register_function(GATE_ANSWER_TOOL_NAME, handler, cancel_on_interruption=False)
