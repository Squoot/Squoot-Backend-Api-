"""The confirmation card: a booking a caller can confirm on their screen, for realtime voice calls.

**Why (2026-10-15, dev calls #19 and #22).** The concierge placed holds and asked "Shall I book
…?". The caller said yes five times, and each time ``submit_gate_answer`` had no transcript: the
vendor's separate transcription pass failed or never came, the tool returned its unheard line, and
nothing could be booked by voice at all. A spoken yes is only as good as its transcript
(``gate_answer.py``: only the caller's own words resume a gate, INV-003). The cascade's action card
did not depend on one, and went with the cascade on 2026-10-12 (``rtvi.py``'s module docstring).
This brings a card back for the realtime path, beside the spoken answer, never instead of it.

**The wire contract** — fixed, the app builds against it; every name here is part of it. Revised
2026-11-22 (`_spec/features/concierge-agent-ui`, D1.15): the card is A2UI.

Server to app, each an RTVI server message (``RTVIServerMessageFrame(data=...)``) whose ``data``
is the Squoot A2UI message ``{"type": "a2ui", "data": {"messages": [...]}}``:

1. A ConfirmBooking card for the armed hold (surface ``confirm-<hold_id>``, hold id and action
   only) — each time a brain turn's result arms or re-asks a gate, when :class:`~concierge.
   transport.gate_answer.VerbatimTranscriptTracker` learns of it (``ask_the_concierge`` and
   ``submit_gate_answer`` alike), and only for a result that will be said (a cancelled exchange's
   never is). Sent only once the app has said it can draw the catalog (4. below, FR-003).
2. ``deleteSurface`` for that surface — the card is to come down: a later turn left no gate armed
   or armed a different hold, the session ended with the hold armed, or the app named a hold that
   is not the armed one (a tap, or a ``confirm_card_shown``).

App to server, each an RTVI client message (``RTVIClientMessageFrame``, ``type`` and ``data``):

3. ``confirm_card_shown`` with ``{"hold_id": <str>}`` — the card is on the screen (a signal, not a
   card: unchanged).
4. ``a2ui_capabilities`` with the app's A2UI renderer capabilities, once per line.
5. ``a2ui_action`` with an A2UI action — a tap on a card.

**A tap.** One that is not a stale Book tap runs ONE brain turn with ``a2ui_action=<the action, as
the app sent it>``, never ``message=`` — the text client's tap, through the same turn a spoken
answer takes (:func:`~concierge.transport.gate_answer.resume_gate`: headers, credential, call-flow
ids, reply tracking, and the same fixed lines for sign-in, busy and a dropped stream). The brain
alone decides whether it answers the gate: only the Book action on the armed hold's card does
(FR-020); any other tap is the caller's turn in words, never a yes. The tracker learns the gate its
result asks about, so the card follows. The reply is said word for word by the realtime vendor
(``say``, ``ConciergeRealtimeLLMService.say_reply``) even if the bot was mid-speech: a tap over
speech cuts it as a press does, then the reply is said.

Turned away, with a log line and a ``card_tap`` step, never reaching the brain: a Book tap on
the card of a hold that is not armed (the card comes down), a malformed action, a renderer error
(logged), a second tap while the first is in flight, and a tap while a spoken answer to the gate is
already on its way to the brain. The other way round, a spoken answer after a tap is a quiet note
to the agent and not a second resume (``gate_answer.py``). One hold is resumed once.

**History (2026-10-29, ``concierge-chat-history`` FR-049).** Each confirm card sent is also
told to ``on_card_sent``, with the brain's confirm payload: the call's concierge history records a
hold's card from it (``transport/history.py``), so a reopened chat shows the card. This module
never imports history, nor history this module: the runner connects the two through
``realtime_stages``.

INV-001/INV-004: this module never imports ``concierge.brain``, never builds a ``Principal`` and
never interprets an answer. It forwards the app's bool to the brain, whose gate decides; a hold id
that is not the armed one never resumes anything. The realtime model never sees the card: its
tools stay ``ask_the_concierge`` and ``submit_gate_answer``. No hold id goes on a log line or a
call-flow step (``observability/call_flow.py``) — they go to the app, whose own they are.
"""

from __future__ import annotations

import asyncio
import logging
from collections import deque
from collections.abc import Callable
from typing import Any

from pipecat.frames.frames import CancelFrame, EndFrame, Frame
from pipecat.processors.frame_processor import FrameDirection, FrameProcessor
from pipecat.processors.frameworks.rtvi.frames import (
    RTVIClientMessageFrame,
    RTVIServerMessageFrame,
)

from concierge.agent_ui import (
    A2UI_MESSAGE_TYPE,
    confirm_surface_id,
    delete_surface,
    supports_catalog,
)
from concierge.agent_ui.actions import (
    CardAction,
    MalformedAction,
    RendererError,
    confirm_answer,
    is_payment_report_action,
    payment_report_message,
    read_renderer_message,
    stale_confirm_hold,
)
from concierge.agent_ui.cards import confirm_card
from concierge.agent_ui.catalog import checked
from concierge.transport.bridge import BrainBridge
from concierge.transport.credentials import CredentialExpired, VoiceCredentialBinding
from concierge.transport.delegation import DELEGATION_SIGN_IN_MESSAGE
from concierge.transport.gate_answer import (
    DEFAULT_GATE_ANSWER_RECOVERY_MESSAGE,
    VerbatimTranscriptTracker,
    resume_gate,
)
from concierge.transport.line_conversation import BrainSessionId, current_session_id

__all__ = [
    "A2UI_MESSAGE_TYPE",
    "ConfirmCardProcessor",
    "RTVI_CLIENT_A2UI_ACTION_TYPE",
    "RTVI_CLIENT_A2UI_CAPABILITIES_TYPE",
    "RTVI_CLIENT_A2UI_ERROR_TYPE",
    "RTVI_CLIENT_CONFIRM_CARD_SHOWN_TYPE",
]

logger = logging.getLogger(__name__)

RTVI_CLIENT_CONFIRM_CARD_SHOWN_TYPE = "confirm_card_shown"
"""The client message saying a hold's card is on the screen."""

RTVI_CLIENT_A2UI_ACTION_TYPE = "a2ui_action"
"""The client message carrying a tap on a card: an A2UI action (`concierge-agent-ui` FR-005)."""

RTVI_CLIENT_A2UI_CAPABILITIES_TYPE = "a2ui_capabilities"
"""The client message carrying the app's A2UI renderer capabilities, once per line (FR-004)."""

RTVI_CLIENT_A2UI_ERROR_TYPE = "a2ui_error"
"""The client message saying the app refused a card: an A2UI renderer ``error``. Logged by its code
only and answered with nothing (FR-005)."""


def _hold_of(data: object) -> str | None:
    """The ``hold_id`` a client message names, or ``None`` when it names none a card could carry."""
    if not isinstance(data, dict):
        return None
    hold_id = data.get("hold_id")
    return hold_id if isinstance(hold_id, str) and hold_id else None


class ConfirmCardProcessor(FrameProcessor):
    """Sends the armed hold's confirmation card to the app and resumes the gate from a tap on it
    (this module's docstring has the contract).

    Placed with the other client-message stages, downstream of Pipecat's RTVI processor and
    upstream of the realtime service (:func:`~concierge.transport.pipeline.build_pipeline`), so it
    sees the app's messages and its interruption reaches the service and the output transport.
    It consumes its own two client messages and forwards every other frame unchanged.

    :meth:`gate_asked` is the tracker's ``on_gate_asked``: the card follows exactly the gate the
    tracker does. ``say`` speaks a tap's reply (the realtime service's ``say_reply``); ``None``
    logs it unsaid. ``on_card_sent`` hears each card sent, with its payload; ``None`` tells nobody.
    """

    def __init__(
        self,
        *,
        tracker: VerbatimTranscriptTracker,
        bridge: BrainBridge,
        session_id: BrainSessionId,
        credential: VoiceCredentialBinding,
        say: Callable[[str], None] | None = None,
        on_card_sent: Callable[[dict[str, Any]], None] | None = None,
        user_location: tuple[float, float] | None = None,
        location_accuracy_m: float | None = None,
        location_status: str | None = None,
        caller_timezone: str | None = None,
        **kwargs: object,
    ) -> None:
        super().__init__(**kwargs)  # type: ignore[arg-type]
        self._tracker = tracker
        self._bridge = bridge
        self._session_id = session_id
        self._credential = credential
        self._say = say
        self._on_card_sent = on_card_sent
        self._user_location = user_location
        self._location_accuracy_m = location_accuracy_m
        self._location_status = location_status
        self._caller_timezone = caller_timezone
        self._cards = False
        """The app said it can draw the catalog (FR-003): until then no card is sent."""
        self._armed: str | None = None
        """The hold the last brain turn left armed."""
        self._sent: str | None = None
        """The hold whose card the app was last sent and not yet told to take down."""
        self._shown: str | None = None
        """The hold whose card the app last reported on its screen."""
        self._tapping = False
        self._tapped_turn: int | None = None
        """The caller's turn (``tracker.turns``) when the last tap was taken."""
        self._words_in_flight = 0
        self._outbox: deque[dict[str, Any]] = deque()
        self._send_task: asyncio.Task[None] | None = None
        self._tap_task: asyncio.Task[None] | None = None

    # --- what the gate answer asks ----------------------------------------------------------

    @property
    def tap_in_flight(self) -> bool:
        """A tap's turn is on its way to the brain."""
        return self._tapping

    @property
    def tapped_this_turn(self) -> bool:
        """The caller tapped since their latest turn: a spoken answer to that turn comes after the
        card's, and never resumes the gate again."""
        return self._tapped_turn is not None and self._tapped_turn == self._tracker.turns

    @property
    def on_screen(self) -> bool:
        """The app reported the armed hold's card on its screen."""
        return self._armed is not None and self._shown == self._armed

    def words_submitted(self) -> None:
        """A spoken answer is on its way to the brain: a tap is turned away until it settles."""
        self._words_in_flight += 1

    def words_settled(self) -> None:
        """That spoken answer's turn ended, however it ended."""
        self._words_in_flight = max(0, self._words_in_flight - 1)

    # --- the card ---------------------------------------------------------------------------

    def gate_asked(self, confirm_payload: dict[str, Any] | None, spoken: bool = True) -> None:
        """A brain turn's result is about to be handed to the vendor, asking about
        ``confirm_payload``'s hold or none (:meth:`VerbatimTranscriptTracker.gate_asked`)."""
        hold_id = confirm_payload.get("hold_id") if confirm_payload is not None else None
        gate = str(hold_id) if hold_id else None
        new_gate = gate != self._armed
        if new_gate:
            self._armed = gate
            self._shown = None
        if self._sent is not None and self._sent != gate:
            self._clear(self._sent, "replaced" if gate is not None else "resolved")
            self._sent = None
        if gate is None or confirm_payload is None or not spoken:
            return
        if self._cards:
            card = checked(
                confirm_card(gate, str(confirm_payload.get("action") or "")),
                card="ConfirmBooking",
            )
            if card is not None:
                self._sent = gate
                self._flow("confirm_card_sent", new_gate=new_gate)
                self._post(card)
        if self._on_card_sent is not None:
            # History records the hold's card whether or not this app could draw it (FR-049): a
            # reopened chat on a newer app draws it.
            self._on_card_sent(dict(confirm_payload))

    def _clear(self, hold_id: str, reason: str) -> None:
        down = self._card_down(hold_id)
        if down is None:
            return
        self._flow("confirm_card_cleared", reason=reason)
        self._post(down)

    def _card_down(self, hold_id: str) -> dict[str, Any] | None:
        """The ``deleteSurface`` for ``hold_id``'s card (FR-014), or ``None`` for an app that
        draws no card."""
        if not self._cards:
            return None
        return checked([delete_surface(confirm_surface_id(hold_id))], card="deleteSurface")

    def _post(self, message: dict[str, Any]) -> None:
        """Send ``message`` to the app, after every message posted before it."""
        self._outbox.append(message)
        if self._send_task is not None and not self._send_task.done():
            return
        try:
            self._send_task = self.create_task(self._send_posted())
        except Exception as exc:
            # Before the pipeline started, or after it ended: no app to send to.
            logger.warning("confirm card: a message could not be sent (%s)", type(exc).__name__)
            self._outbox.clear()

    async def _send_posted(self) -> None:
        while self._outbox:
            message = self._outbox.popleft()
            await self.push_frame(RTVIServerMessageFrame(data=message), FrameDirection.DOWNSTREAM)

    # --- frames -----------------------------------------------------------------------------

    async def process_frame(self, frame: Frame, direction: FrameDirection) -> None:
        await super().process_frame(frame, direction)

        if isinstance(frame, RTVIClientMessageFrame):
            if frame.type == RTVI_CLIENT_CONFIRM_CARD_SHOWN_TYPE:
                self._card_shown(frame.data)
                return
            if frame.type == RTVI_CLIENT_A2UI_CAPABILITIES_TYPE:
                self._cards = supports_catalog(frame.data)
                logger.info("confirm card: the app can draw cards: %s", self._cards)
                return
            if frame.type == RTVI_CLIENT_A2UI_ACTION_TYPE:
                await self._tap(frame.data)
                return
            if frame.type == RTVI_CLIENT_A2UI_ERROR_TYPE:
                try:
                    error = read_renderer_message(frame.data)
                except MalformedAction:
                    error = None
                code = error.code if isinstance(error, RendererError) else "malformed"
                logger.warning("confirm card: the app refused a card (code=%s)", code)
                return
        elif isinstance(frame, EndFrame):
            # The session ends with the card up: the app is told to take it down, best effort,
            # ahead of the end itself. A CancelFrame's end has nobody left to tell.
            if self._sent is not None:
                down = self._card_down(self._sent)
                if down is not None:
                    self._flow("confirm_card_cleared", reason="session_end")
                    self._outbox.append(down)
                self._sent = None
            await self._send_the_rest()
            await self._stop_tap()
        elif isinstance(frame, CancelFrame):
            await self._stop_sending()
            await self._stop_tap()

        await self.push_frame(frame, direction)

    async def cleanup(self) -> None:
        # The base class leaves tasks made with `create_task` to the subclass.
        await self._stop_sending()
        await self._stop_tap()
        await super().cleanup()  # type: ignore[no-untyped-call]

    async def _send_the_rest(self) -> None:
        """Send every message still posted, in order, before the frame being handled goes on."""
        task = self._send_task
        if task is not None and not task.done() and task is not asyncio.current_task():
            await task
        await self._send_posted()

    async def _stop_sending(self) -> None:
        task, self._send_task = self._send_task, None
        if task is not None and task is not asyncio.current_task():
            await self.cancel_task(task)

    async def _stop_tap(self) -> None:
        task, self._tap_task = self._tap_task, None
        if task is not None and task is not asyncio.current_task():
            await self.cancel_task(task)

    def _card_shown(self, data: object) -> None:
        hold_id = _hold_of(data)
        if hold_id is None:
            logger.info("confirm card: confirm_card_shown with no hold id; ignored")
            return
        current = self._armed is not None and hold_id == self._armed
        self._flow("confirm_card_shown", current=current)
        if current:
            self._shown = hold_id
            return
        logger.info("confirm card: the app shows a card for a hold that is not armed")
        self._clear(hold_id, "stale_shown")

    async def _tap(self, data: object) -> None:
        """Take a tap, or turn it away. Every check and the claim run with no await between them,
        so two taps, or a tap and a spoken answer, never both resume one gate."""
        try:
            tap = read_renderer_message(data)
        except MalformedAction:
            self._ignored("malformed")
            return
        if isinstance(tap, RendererError):
            logger.warning(
                "confirm card: the app refused a card (code=%s surface=%s)",
                tap.code,
                tap.surface_id,
            )
            return
        assert isinstance(tap, CardAction) and isinstance(data, dict)
        relayed: dict[str, Any] = dict(data)
        if is_payment_report_action(tap):
            # The card payment's own report is relayed as the contract's four fields and nothing
            # else (concierge-prepaid-checkout INV-008); the brain decides what it matches.
            reduced = payment_report_message(tap)
            if reduced is None:
                self._ignored("malformed")
                return
            relayed = reduced
        confirmed = confirm_answer(tap, self._armed)
        stale = stale_confirm_hold(tap, self._armed)
        if stale is not None:
            self._ignored("no_gate" if self._armed is None else "stale_hold")
            # The card on the screen is for no hold this call can resume: take it down.
            self._clear(stale, "stale_tap")
            return
        if self._tapping:
            self._ignored("tap_in_flight", confirmed=confirmed)
            return
        if self._words_in_flight:
            self._ignored("answer_in_flight", confirmed=confirmed)
            return
        try:
            bearer_token = self._credential.bearer_token()
        except CredentialExpired:
            # Not an outage: the caller has to reopen or sign back in, as the tools tell them (R11).
            self._ignored("credential_expired", confirmed=confirmed)
            self._speak(DELEGATION_SIGN_IN_MESSAGE)
            return
        self._tapping = True
        self._tapped_turn = self._tracker.turns
        logger.info("confirm card: tap taken (book=%s)", confirmed)
        self._flow("card_tap", outcome="submitted", confirmed=confirmed)
        if self._tracker.speaking_to_caller:
            # The caller acted over the bot's speech, as a press does: it stops now (FR-008), and
            # the tap's reply is said once it has.
            await self.broadcast_interruption()  # type: ignore[no-untyped-call]
        try:
            self._tap_task = self.create_task(self._resume_tapped(bearer_token, relayed))
        except Exception as exc:
            self._tapping = False
            logger.warning("confirm card: the tap could not be submitted (%s)", type(exc).__name__)

    async def _resume_tapped(self, bearer_token: str, action: dict[str, Any]) -> None:
        exchange = self._tracker.exchange
        try:
            text, outcome = await resume_gate(
                bridge=self._bridge,
                session_id=current_session_id(self._session_id),
                bearer_token=bearer_token,
                tracker=self._tracker,
                a2ui_action=action,
                user_location=self._user_location,
                location_accuracy_m=self._location_accuracy_m,
                location_status=self._location_status,
                caller_timezone=self._caller_timezone,
                what="confirm tap",
            )
        except asyncio.CancelledError:
            raise
        except Exception as exc:
            # Never left unanswered: the caller tapped and is waiting to hear what happened.
            logger.warning("confirm card: the tap's turn failed (%s)", type(exc).__name__)
            text, outcome = DEFAULT_GATE_ANSWER_RECOVERY_MESSAGE, "failed"
        finally:
            self._tapping = False
        logger.info("confirm card: the tap's turn ended (%s)", outcome)
        if self._tracker.exchange != exchange:
            # Like every other result of a cancelled exchange, never said (`realtime.py`, point 1).
            logger.info("confirm card: the exchange was cancelled; the tap's reply is not said")
            return
        self._speak(text)

    def _speak(self, text: str) -> None:
        if self._say is None:
            logger.warning("confirm card: no way to say the tap's reply (%d chars)", len(text))
            return
        self._say(text)

    def _ignored(self, reason: str, *, confirmed: bool | None = None) -> None:
        logger.info("confirm card: tap ignored (%s)", reason)
        self._flow("card_tap", outcome="ignored", reason=reason, confirmed=confirmed)

    def _flow(self, event: str, **fields: Any) -> None:
        if self._tracker.call_flow is not None:
            self._tracker.call_flow.flow(event, **fields)
