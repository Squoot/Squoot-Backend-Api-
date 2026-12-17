"""The ``ask_the_concierge`` delegation tool (`realtime-voice-front` #92/#98, FR-011/FR-012/
FR-013/FR-014, ADR-0014) — the fast agent's ONLY way to reach the brain.

**What this is not.** This is a lane-routing tool, not a booking tool: it forwards a caller
request to the LangGraph brain over the existing ``POST /v1/chat`` contract
(:class:`~concierge.transport.bridge.BrainBridge`) and returns the assembled text. It holds no
``hold_*``/``confirm_booking`` capability and never will (INV-001) — every write still passes the
brain's own two-phase confirm gate, unchanged by this module. See ``docs/VOICE-REALTIME.md`` §5.3
for the design; ``_TOOL_NAMES``/``SIDE_EFFECTING_TOOLS`` (``tests/unit/test_transport_pipeline.py``,
``tools/__init__.py``) is what proves this tool never collides with a brain tool name.

**Non-blocking by construction, not by convention.** :func:`register_ask_the_concierge` calls
``LLMService.register_function(..., cancel_on_interruption=False)`` — Pipecat's own documented
async-tool contract (``services/llm_service.py:770-775``): *"the LLM continues the conversation
immediately without waiting for the result, and the result is injected later via a developer
message."* Registering it non-blocking is the whole of FR-012; nothing in this module manages
concurrency itself.

**Result delivery: Pipecat writes it, the service sends it.** Calling ``result_callback(text)``
from inside the handler hands the result to Pipecat's own context aggregator
(``processors/aggregators/llm_response_universal.py``), which turns it into a
``build_final_result_message`` (``processors/aggregators/async_tool_messages.py:209``) in the
context. Getting it from there onto the wire is the realtime service's job, not the aggregator's:
the aggregator's own push silently skipped results whenever it believed the caller was speaking,
and lost the caller's first answer of every session (2026-10-06, ``transport/realtime.py`` point
4). So the callback also passes ``on_context_updated`` — the service's
``deliver_completed_results``, which sends the result as a ``function_call_output`` as soon as that
is safe. An LLM without that method keeps Pipecat's own delivery unchanged. This
module never builds that message or touches the wire itself.

**Abandonment is Pipecat's too (FR-014).** When the fast agent decides a pending delegation is
stale (topic change, explicit "never mind"), it calls the vendor-injected, auto-registered
``cancel_ask_the_concierge`` tool (``utils/async_tool_cancellation.py``). Pipecat cancels the asyncio
task running this handler directly (``LLMService._cancel_function_calls_by_tool_call_id`` →
``cancel_task``) — the handler's own ``await self._bridge.iter_turn(...)`` raises
``asyncio.CancelledError`` and unwinds before ever reaching ``result_callback``. FR-014's guarantee
("an abandoned delegation's result is NEVER spoken") holds because a cancelled task cannot call a
callback it never reached, not because of any check this module performs. The handler must never
swallow ``CancelledError`` — letting it propagate is what keeps the guarantee true.

**Delegation timeout (contract table row): bounded here, not by Pipecat's own ``timeout_secs``.**
``register_function(timeout_secs=...)`` exists, but its own timeout path calls
``result_callback(None)`` — a hollow result, which is exactly the "invented result" FR-014's
sibling contract row forbids. So this module bounds the brain call itself
(``asyncio.wait_for`` around ``iter_turn``) and, on a timeout or a dropped stream
(:class:`~concierge.transport.bridge.StreamDropped`), calls ``result_callback`` with a
recovery-shaped phrase — a real, spoken result, just never an invented answer to what the caller
asked.

INV-001/INV-004: this module never imports ``concierge.brain``, never builds a ``Principal``, and
never classifies anything — it forwards a caller utterance out and a brain reply back.
"""

from __future__ import annotations

import asyncio
import logging
import time
import uuid
from collections.abc import Awaitable, Callable
from typing import TYPE_CHECKING, Any

from pipecat.adapters.schemas.function_schema import FunctionSchema
from pipecat.frames.frames import FunctionCallResultProperties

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
from concierge.transport.line_conversation import BrainSessionId, current_session_id
from concierge.transport.rtvi import gate_question_text

if TYPE_CHECKING:
    from pipecat.services.llm_service import FunctionCallParams, LLMService

    from concierge.transport.heard import ReplyPlayback

__all__ = [
    "ASK_THE_CONCIERGE_SCHEMA",
    "ASK_THE_CONCIERGE_TOOL_NAME",
    "DEFAULT_DELEGATION_RECOVERY_MESSAGE",
    "DEFAULT_DELEGATION_TIMEOUT_SECONDS",
    "DELEGATION_BUSY_MESSAGE",
    "DELEGATION_SIGN_IN_MESSAGE",
    "append_turn_event_text",
    "confirmation_text",
    "register_ask_the_concierge",
    "result_properties",
]

logger = logging.getLogger(__name__)

GateListener = Callable[[dict[str, Any] | None], None]
"""Told the ``confirm`` payload a completed brain turn ended on, or ``None`` when it left no gate
armed."""

CallerWords = Callable[[], Awaitable[str | None]]
"""Gives the caller's own transcript of the turn a delegation came from, or ``None`` when there is
none to give (the gate-answer tracker's ``caller_words``). Waits briefly for a late one itself."""

ASK_THE_CONCIERGE_TOOL_NAME = "ask_the_concierge"
"""``docs/VOICE-REALTIME.md`` §5.3's exact name — checked against ``_TOOL_NAMES`` (every live brain
tool name plus ``SIDE_EFFECTING_TOOLS``) by ``test_no_transport_module_contains_reasoning_tool_or_
identity_logic``, so a future brain tool renamed to collide with this one fails that test loudly."""

DEFAULT_DELEGATION_TIMEOUT_SECONDS = 45.0
"""How long one delegation may run before this module gives up on it and speaks the recovery
message (the contract table's "delegation times out" row) rather than waiting indefinitely.

Raised 20.0 → 30.0 on 2026-09-15, after a live call where every tool-backed turn spoke the
recovery line. The brain was not failing: it answered correctly in 21s, one second past the
budget, so the caller heard "I'm having trouble reaching the booking system" while a good answer
arrived unheard a moment later. The root cause was reasoning latency and is fixed at its source
(``Settings.reasoning_effort`` now defaults to 'minimal', which took the same turn to ~2s); this
number moved as well because a timeout sitting a hair under the observed worst case turns a slow
turn into a false failure, which is worse than a slow answer.

Raised 30.0 → 45.0 on 2026-10-08, for the same failure a second time. "A haircut in London, UK"
took the brain 35s: about 85% of it DeepSeek's hidden reasoning (which ``reasoning_effort`` never
reached), plus a cold coverage read that ran into the backend client's 2.5s timeout and a model
round spent listing the covered countries before the search. This module gave up at 30s and the
caller heard the recovery line while the answer was still on its way. Each cause is fixed at its
source — ``Settings.deepseek_thinking``, coverage kept warm in the background
(``HttpBackend.keep_coverage_warm``), a named country searched straight away — and the budget
moved again so the next slow turn is a late answer, not a false failure.

It matches the brain bridge's own ``read_timeout``, so the two give up together rather than one
pre-empting the other. A longer wait adds no acks: the realtime agent still says at most its
opening ack and one wait ack per delegation (``transport/realtime.py``)."""

DEFAULT_DELEGATION_RECOVERY_MESSAGE = (
    "I'm having trouble reaching the booking system right now — let's try that again in a moment."
)
"""Spoken when a delegation times out or the brain stream drops before completing (contract table:
"speak a recovery-shaped message; do not invent a result"). Generic by design: never
tool-specific, never a guess at what the brain might have said."""

DELEGATION_SIGN_IN_MESSAGE = (
    "I couldn't confirm it's you just now — please reopen the app or sign back in, and we'll "
    "carry on from there."
)
"""Spoken when the brain refuses the caller's credential (401/403), or it had already expired.
Trying again would be refused the same way, so it says what will work instead of blaming the
booking system (audit 2026-10-14)."""

DELEGATION_BUSY_MESSAGE = "Things are busy on my end right now — try that again in a moment."
"""Spoken when the brain turns a delegation away for now (429): busy, not down."""

ASK_THE_CONCIERGE_SCHEMA = FunctionSchema(
    name=ASK_THE_CONCIERGE_TOOL_NAME,
    description=(
        "Delegate a caller request to the concierge system for anything requiring real data or "
        "action: availability, prices, bookings, cancellations, waitlists. This call runs in the "
        "background — keep talking to the caller naturally while it completes; you will be given "
        "the result to speak once it arrives. Never guess or invent availability, prices, or "
        "booking details yourself — always delegate for them. "
        "The result you are given is already the exact words to say: speak it back verbatim, "
        "word for word — never paraphrase, summarise, or reword the business name, the day and "
        "time, or the price it contains. Never read out a card number or any payment detail, "
        "even if one were ever present in a result."
    ),
    properties={
        "request": {
            "type": "string",
            "description": (
                "The caller's request, written as the caller would say it, in the first person "
                '("I\'d like a haircut in London, UK next Wednesday", "I\'ll take the Skin '
                "Fade\"). Never use the caller's name and never start with a greeting: the "
                'concierge answers whoever wrote the request, so "Ann is looking for a haircut" '
                'comes back to Ann as "Ann prefers…". Give enough context for the concierge '
                "system to act on it (what they want, any dates/times/services already "
                "mentioned in this call). Keep any place and any country the caller said word "
                'for word ("London, UK", not "London"): which country they meant decides '
                'where the search looks. Say "near me" only when the caller named no place: '
                'never add "near me", "nearby" or "my current location" to a request that '
                'names one ("a haircut in London, UK", never "a haircut in London, UK near my '
                'current location") — the two contradict each other.'
            ),
        }
    },
    required=["request"],
)
"""No ``handler=`` attached here deliberately: :func:`register_ask_the_concierge` calls
``register_function`` explicitly so ``cancel_on_interruption=False`` is set (FR-012) — the
``FunctionSchema.handler`` auto-registration path has no way to express that option."""


def result_properties(llm: Any) -> FunctionCallResultProperties | None:
    """The properties a brain-backed tool's ``result_callback`` passes so ``llm`` hears the moment
    the result is in its context — ``None`` for an LLM that leaves delivery to Pipecat (see the
    module docstring)."""
    deliver = getattr(llm, "deliver_completed_results", None)
    if deliver is None:
        return None
    return FunctionCallResultProperties(on_context_updated=deliver)


def confirmation_text(confirm_payload: dict[str, Any]) -> str:
    """The exact question the caller must hear for a ``confirm`` event: the readback, itself a
    yes/no question, or the brain's own re-ask wording
    (:func:`~concierge.transport.rtvi.gate_question_text`).

    Never followed by the trailing "Please say yes to confirm, or no to cancel." the STT/TTS
    cascade spoke (2026-10-09): it added three seconds after the question in which a caller's natural "yes" counted as a barge-in
    on a question they had heard, and forced a restatement."""
    return gate_question_text(confirm_payload)


def append_turn_event_text(pieces: list[str], event: Any) -> None:
    """Fold one brain event into the text a realtime tool result will speak.

    ``token`` text is spoken as streamed; an ``error`` appends its notice; a ``confirm`` appends the
    confirmation question. The last matters: a hold turn often has no ``token`` text at all, only
    ``action`` + ``confirm``, and without it the result was empty — the caller heard the recovery
    line instead of the question and could never say yes (#159). The realtime model is told to
    speak the result verbatim, so this is the one place the question reaches it.
    """
    if event.type is EventType.TOKEN:
        text = event.data.get("text", "")
        if text:
            pieces.append(text)
    elif event.type is EventType.ERROR:
        # A brain-side error still terminates the turn normally (TERMINAL_EVENTS) — surfaced
        # to the caller as whatever text the brain already produced plus this notice, never
        # silently dropped and never invented beyond what the brain itself said.
        message = event.data.get("message", "the concierge hit an error")
        pieces.append(f" {message}" if pieces else message)
    elif event.type is EventType.CONFIRM:
        question = confirmation_text(event.data)
        if question:
            pieces.append(f" {question}" if pieces else question)


def _assemble_delegation_text(bridge_events_text: list[str]) -> str:
    """Join a delegation's streamed ``token`` events the same way a spoken turn would be heard —
    a single string, never re-split into sentences here: the realtime vendor speaks the whole
    tool result as one utterance."""
    return "".join(bridge_events_text).strip()


async def _run_delegation(
    *,
    bridge: BrainBridge,
    session_id: str,
    bearer_token: str,
    request_text: str,
    user_location: tuple[float, float] | None,
    caller_timezone: str | None,
    location_accuracy_m: float | None = None,
    location_status: str | None = None,
    on_gate: GateListener | None = None,
    call_flow: ConversationRecorder | None = None,
    tool_call_id: str | None = None,
    replies: ReplyPlayback | None = None,
    turn_id: str | None = None,
    replies_heard: dict[str, int] | None = None,
    caller_words: CallerWords | None = None,
) -> str:
    """Submit one turn to the brain and return its assembled text, or raise
    :class:`~concierge.transport.bridge.StreamDropped` on a mid-turn failure. The caller (the
    handler closure built by :func:`_build_ask_the_concierge_handler`) is the one place that
    decides what an exception here means for the spoken result — this function never touches
    ``result_callback`` itself, so it stays a plain, testable "one turn in, one string out"
    coroutine. ``on_gate`` hears which gate, if any, a completed turn asks about. ``call_flow``
    and ``tool_call_id`` name the call and the tool call the turn is logged under. ``replies``
    hears the reply's text (``transport/heard.py``): the turn is ``turn_id``, and
    ``replies_heard`` reports what the caller heard of earlier ones.

    ``caller_words`` gives the caller's own transcript of the turn this delegation came from, sent
    beside ``request_text`` so the brain reads what the caller said and not only the agent's
    wording of it (P12: "next week" was lost on 2026-10-09). Its short wait for a late transcript
    runs inside this coroutine, so the delegation's own timeout bounds it too. None, or anything
    going wrong getting them, sends ``request_text`` alone, exactly as before.
    """
    words = await _caller_words(caller_words)
    pieces: list[str] = []
    gate: dict[str, Any] | None = None
    async for event in bridge.iter_turn(
        session_id,
        bearer_token=bearer_token,
        message=request_text,
        caller_words=words,
        user_location=user_location,
        caller_timezone=caller_timezone,
        location_accuracy_m=location_accuracy_m,
        location_status=location_status,
        # This path greets for itself — the agent's own reply or its opening ack — so the brain's
        # first-turn "Hi …," would be the caller's second hello (2026-10-09).
        voice_greeted=True,
        # The request is the agent's paraphrase, so the brain never reads it as a yes or a no to a
        # pending confirmation: only the caller's own words, through `submit_gate_answer`, are.
        delegated=True,
        **followed(
            call_flow, turn_id=turn_id, tool_call_id=tool_call_id, replies_heard=replies_heard
        ),
    ):
        append_turn_event_text(pieces, event)
        if event.type is EventType.TOKEN and replies is not None and turn_id is not None:
            replies.received(turn_id, event.data.get("text", ""))
        if event.type is EventType.CONFIRM:
            gate = event.data
    if on_gate is not None:
        on_gate(gate)
    return _assemble_delegation_text(pieces)


async def _caller_words(source: CallerWords | None) -> str | None:
    """The caller's words from ``source``, or ``None``: the delegation then goes as the agent's
    wording alone. Fails safe, never loud: a delegation must not be lost over a transcript.
    Cancellation still propagates (the delegation is being abandoned)."""
    if source is None:
        return None
    try:
        words = await source()
    except Exception:
        logger.warning("voice delegation: could not read the caller's transcript", exc_info=True)
        words = None
    words = words.strip() if isinstance(words, str) else None
    if not words:
        logger.info("voice delegation: no caller transcript; sending the agent's request alone")
        return None
    return words


def _build_ask_the_concierge_handler(
    *,
    bridge: BrainBridge,
    session_id: BrainSessionId,
    credential: VoiceCredentialBinding,
    user_location: tuple[float, float] | None,
    caller_timezone: str | None,
    timeout_seconds: float,
    location_accuracy_m: float | None = None,
    location_status: str | None = None,
    voice_session_id: str | None = None,
    on_gate: GateListener | None = None,
    call_flow: ConversationRecorder | None = None,
    replies: ReplyPlayback | None = None,
    caller_words: CallerWords | None = None,
) -> Any:
    """Build the ``FunctionCallHandler`` closure :func:`register_ask_the_concierge` registers.

    A closure, not a class: every argument here is fixed for the life of one voice session (the same
    ``session_id``/``credential``/``bridge`` every other stage in this session already shares —
    FR-028's convention), so there is nothing to inject per-call beyond what the LLM itself sends
    as the tool's ``request`` argument.
    """
    log_session_id = voice_session_id or current_session_id(session_id)

    async def answer(params: FunctionCallParams, text: str) -> None:
        await params.result_callback(text, properties=result_properties(params.llm))

    def tool_end(params: FunctionCallParams, begun: float, outcome: str) -> None:
        if call_flow is not None:
            call_flow.flow(
                "tool_end",
                tool=ASK_THE_CONCIERGE_TOOL_NAME,
                tool_call_id=params.tool_call_id,
                duration_ms=round((time.monotonic() - begun) * 1000),
                outcome=outcome,
            )

    async def handler(params: FunctionCallParams) -> None:
        begun = time.monotonic()
        if call_flow is not None:
            call_flow.flow(
                "tool_start", tool=ASK_THE_CONCIERGE_TOOL_NAME, tool_call_id=params.tool_call_id
            )
        request_text = str(params.arguments.get("request", "")).strip()
        if not request_text:
            # Fails closed rather than forwarding an empty transcript as a brain turn — the model
            # calling this tool with no request is a model-side defect, not a delegation to run.
            tool_end(params, begun, "empty_request")
            await answer(params, "I didn't catch what to look into — could you say that again?")
            return

        try:
            bearer_token = credential.bearer_token()
        except CredentialExpired:
            # Read before running: an already-dead credential never reaches the bridge at all.
            # The session-level expiry teardown is the runner's job; this handler only owns not
            # forwarding a dead token.
            tool_end(params, begun, "credential_expired")
            await answer(params, DELEGATION_SIGN_IN_MESSAGE)
            return

        started = time.monotonic()
        logger.info(
            "voice delegation started: session_id=%r tool=%r tool_call_id=%r",
            log_session_id,
            ASK_THE_CONCIERGE_TOOL_NAME,
            params.tool_call_id,
        )
        # The turn's id, under which the brain keeps its reply, and what the caller heard of the
        # replies before it (`transport/heard.py`).
        turn_id = uuid.uuid4().hex
        replies_heard = replies.reports() if replies is not None else {}
        if replies is not None:
            replies.begun(turn_id)

        def unspoken() -> None:
            # Cancelled, timed out or dropped: whatever the brain kept was never spoken, and the
            # reports may never have reached it.
            if replies is not None:
                replies.never_spoken(turn_id)
                replies.restore(replies_heard)

        try:
            result_text = await asyncio.wait_for(
                _run_delegation(
                    bridge=bridge,
                    # The line's conversation as this turn starts (D2): the line may move later.
                    session_id=current_session_id(session_id),
                    bearer_token=bearer_token,
                    request_text=request_text,
                    user_location=user_location,
                    caller_timezone=caller_timezone,
                    location_accuracy_m=location_accuracy_m,
                    location_status=location_status,
                    on_gate=on_gate,
                    call_flow=call_flow,
                    tool_call_id=params.tool_call_id,
                    replies=replies,
                    turn_id=turn_id,
                    replies_heard=replies_heard,
                    caller_words=caller_words,
                ),
                timeout=timeout_seconds,
            )
        except TimeoutError:
            # Contract table: "Delegation times out" -> "Speak a recovery-shaped message; do not
            # invent a result". `asyncio.wait_for` cancels the inner `_run_delegation` coroutine on
            # timeout (closing the bridge's `iter_turn` generator, aborting the HTTP stream per
            # `bridge.py`'s own cancellation contract) before this branch ever runs, so no
            # brain-produced text can leak into the spoken result after the deadline.
            logger.warning(
                "delegation timed out after %.1fs for session_id=%r",
                timeout_seconds,
                log_session_id,
            )
            unspoken()
            tool_end(params, begun, "timeout")
            await answer(params, DEFAULT_DELEGATION_RECOVERY_MESSAGE)
            return
        except BrainUnauthorized as refused:
            logger.warning(
                "delegation refused the caller's credential (status=%d) for session_id=%r",
                refused.status,
                log_session_id,
            )
            unspoken()
            tool_end(params, begun, "unauthorized")
            await answer(params, DELEGATION_SIGN_IN_MESSAGE)
            return
        except BrainBusy:
            logger.warning("delegation turned away as busy (429) for session_id=%r", log_session_id)
            unspoken()
            tool_end(params, begun, "busy")
            await answer(params, DELEGATION_BUSY_MESSAGE)
            return
        except StreamDropped as dropped:
            cause = dropped.__cause__
            logger.warning(
                "delegation stream dropped mid-turn for session_id=%r cause=%s",
                log_session_id,
                f"{type(cause).__name__}: {cause}" if cause is not None else "stream ended early",
            )
            unspoken()
            tool_end(params, begun, "dropped")
            await answer(params, DEFAULT_DELEGATION_RECOVERY_MESSAGE)
            return
        except asyncio.CancelledError:
            # FR-014, abandonment: Pipecat cancels this handler's own task when the fast agent
            # calls the built-in `cancel_ask_the_concierge`, or the app cancels the exchange, and the
            # only correct reaction is to let the cancellation unwind past `result_callback`
            # entirely, never call it — so it is logged and re-raised, never swallowed. Logged at
            # all because a dev call (2026-10-07) lost its search with no line saying it ended.
            logger.info(
                "voice delegation cancelled after %.1fs: session_id=%r tool_call_id=%r",
                time.monotonic() - started,
                log_session_id,
                params.tool_call_id,
            )
            unspoken()
            tool_end(params, begun, "cancelled")
            raise

        tool_end(params, begun, "ok" if result_text else "empty")
        if not result_text:
            # The brain answered but produced no text at all (e.g. only actions/confirm events, no
            # token events) — never speak an empty string as though it were a real answer.
            result_text = DEFAULT_DELEGATION_RECOVERY_MESSAGE

        # FR-019: record this delegation as a tool-call span on the SAME observability channel
        # every other tool-shaped event in this package already uses — plain stdlib `logging`
        # (`runner.py`, `session.py` and `telemetry.py`'s `TurnLatencyLog` all log through this
        # identical `logger.info` idiom).
        # Not a second, ad-hoc telemetry path (A6/`concierge-pii-egress-controls`): no new sink, no
        # new client, and the log line carries call bookkeeping only — session/tool/call ids and a
        # character count — never the caller's request text or the spoken result itself, matching
        # `observability/logging.py`'s floor on what vendor/application logs may carry.
        logger.info(
            "voice delegation tool call: session_id=%r tool=%r tool_call_id=%r result_chars=%d",
            log_session_id,
            ASK_THE_CONCIERGE_TOOL_NAME,
            params.tool_call_id,
            len(result_text),
        )
        if replies is not None:
            # The text is kept so a reply the caller misses can be said again (T-16, #200).
            replies.handed_over(turn_id, result_text)
        await answer(params, result_text)

    return handler


def register_ask_the_concierge(
    llm: LLMService[Any],
    *,
    bridge: BrainBridge,
    session_id: BrainSessionId,
    credential: VoiceCredentialBinding,
    user_location: tuple[float, float] | None = None,
    caller_timezone: str | None = None,
    timeout_seconds: float = DEFAULT_DELEGATION_TIMEOUT_SECONDS,
    location_accuracy_m: float | None = None,
    location_status: str | None = None,
    voice_session_id: str | None = None,
    on_gate: GateListener | None = None,
    call_flow: ConversationRecorder | None = None,
    replies: ReplyPlayback | None = None,
    caller_words: CallerWords | None = None,
) -> None:
    """Register :data:`ASK_THE_CONCIERGE_TOOL_NAME` on ``llm`` as a non-blocking async tool
    (FR-011/FR-012). ``call_flow`` is the call's recorder: each delegation is logged as a tool
    span and a brain turn (``observability/call_flow.py``).

    ``caller_words`` gives the caller's own transcript of the turn each delegation came from (the
    session's gate-answer tracker's ``caller_words``), sent to the brain beside the agent's
    ``request`` (P12). ``None``, or no transcript to give, sends the ``request`` alone.

    ``on_gate`` is told, after each completed delegation, which gate its result asks about — the
    session's gate-answer tracker, which must know which speech carried the gate's question
    (``gate_answer.py``). ``None`` tells nobody.

    ``replies`` is told of each delegation's reply — its text, and whether it was handed over to be
    spoken — so the next brain turn can report what the caller heard of it (``transport/heard.py``,
    the gate-answer tracker's). ``None`` reports nothing.

    ``session_id`` is the brain thread this session's turns go to; ``voice_session_id`` is the id
    the voice session's own log lines carry (``session.py``), used in this tool's log lines so one
    search finds a whole call. It defaults to ``session_id``.

    ``llm`` is any Pipecat ``LLMService`` — typed against the base class rather than
    ``OpenAIRealtimeLLMService`` specifically, since ``register_function`` is inherited, unmodified,
    from ``LLMService`` and this module has no reason to depend on the realtime service's own
    surface. Callers (:func:`~concierge.transport.pipeline.realtime_stages`) still need to also add
    :data:`ASK_THE_CONCIERGE_SCHEMA` to the service's advertised tools
    (``session_properties.tools``) — this function only wires the HANDLER side (the "executed by
    our process" half of the ``register_function`` seam); advertising the schema to the vendor is a
    separate, one-line step so the two concerns (what the model may call vs. what runs when it
    does) stay independently readable at the call site.

    ``cancel_on_interruption=False`` is the entire mechanism behind FR-012 ("the fast agent
    continues speaking while it runs") — see this module's docstring for why nothing else is
    needed to achieve that.
    """
    handler = _build_ask_the_concierge_handler(
        bridge=bridge,
        session_id=session_id,
        credential=credential,
        user_location=user_location,
        caller_timezone=caller_timezone,
        timeout_seconds=timeout_seconds,
        location_accuracy_m=location_accuracy_m,
        location_status=location_status,
        voice_session_id=voice_session_id,
        on_gate=on_gate,
        call_flow=call_flow,
        replies=replies,
        caller_words=caller_words,
    )
    llm.register_function(
        ASK_THE_CONCIERGE_TOOL_NAME,
        handler,
        cancel_on_interruption=False,
    )
