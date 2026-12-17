"""The conversation a voice line is on, and the chat boundaries that move it (D2/D3, 2026-10-29).

**One brain thread per conversation (D2).** A voice line's brain session id IS its conversation id
(a lowercase uuid), the same id the text channel (``concierge.textline``) sends as its brain
``session_id``. Both channels therefore reach one brain thread, ``"{user_id}:{conversation_id}"``,
and a caller who switches between typing and talking keeps the context, an armed gate included.
The id is minted when the line starts (or is the conversation the offer continued), so it exists
before the first brain turn; history still records nothing until the client speaks (FR-002).

**Chat boundaries (D3).** Home holds the app's only voice line; the Chats chat uses that same line.
Opening or leaving a chat never redials. The app tells the line instead, with the client messages
the Go gateway (``squoot_voice``, ``internal/phone/line.go``) takes:

- ``chat_open`` ``{conversation_id: <uuid> | null}``: the chat on screen is that conversation, or a
  new one. The latest ``chat_open`` before a press wins; the app sends it again once the chat's
  conversation id becomes known (the text channel's ``accepted``).
- ``chat_close`` ``{}``: the chat is gone. The conversation it was on is over for the line, and
  Home's next press starts a new one (the Go gateway's ``ChatClosed`` "ends the conversation").

**The move is lazy: it happens at the next press, never at the boundary itself.** Moving the line
replaces the OpenAI realtime session (the vendor holds the spoken turns, so a new conversation
needs a fresh one, seeded with the conversation's history), which this pipeline does with the same
replacement it uses for a scheduled rotation (``realtime.py``). Doing that at every ``chat_open``/
``chat_close`` would cut a Home reply or a delegation in flight when a chat merely opens, spend a
vendor session on every chat the caller only types in or glances at, and run against the
replacement cap (5 in 5 minutes, then the call ends) on a caller browsing chats. A press is the one
moment the caller has said "this conversation, now", and the moment a new exchange starts anyway:
the press is preceded by a synthetic ``push_to_talk_cancel``, the same drop of everything the old
exchange still had running that closing the sheet causes, then the vendor session is replaced (not
counted toward the cap) and the press's audio is replayed into the new session.

**The app learns a conversation the line started.** At the release of the first press in a
conversation the line minted (not one the app named), the line sends
``server-message {type: "conversation_started", conversation_id}``, so typing after talking in a
new chat continues the same conversation. The release, not the transcript: the caller's transcript
is consumed next to the realtime service and never reaches this stage, and a release is the moment
the caller's turn exists. History still creates the conversation with the client's first words
(FR-002); a text message naming an id history has not seen yet creates it the same way.

INV-001: nothing here reasons or decides what words mean; it routes on message ``type`` alone.
"""

from __future__ import annotations

import asyncio
import contextlib
import logging
import uuid
from collections.abc import Awaitable, Callable, Sequence
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any

from pipecat.frames.frames import Frame, InputAudioRawFrame, SystemFrame
from pipecat.processors.frame_processor import FrameDirection, FrameProcessor
from pipecat.processors.frameworks.rtvi.frames import (
    RTVIClientMessageFrame,
    RTVIServerMessageFrame,
)

if TYPE_CHECKING:
    from concierge.conversation_history import HistoryMessage
    from concierge.observability.conversation_log import ConversationRecorder

__all__ = [
    "BrainSeeder",
    "ConversationReader",
    "HistorySwitch",
    "SwitchListener",
    "CHAT_CLOSE_TYPE",
    "CHAT_OPEN_TYPE",
    "CONVERSATION_STARTED_MESSAGE_TYPE",
    "BrainSessionId",
    "ChatBoundaryProcessor",
    "ConversationSwitchFrame",
    "LineConversation",
    "canonical_conversation_id",
    "current_session_id",
]

logger = logging.getLogger(__name__)

CHAT_OPEN_TYPE = "chat_open"
CHAT_CLOSE_TYPE = "chat_close"
"""The client-message types, named as the Go gateway names them (``line.go``)."""

CONVERSATION_STARTED_MESSAGE_TYPE = "conversation_started"
"""``server-message {type, conversation_id}``: the line started this conversation."""

_PUSH_TO_TALK_START = "push_to_talk_start"
_PUSH_TO_TALK_STOP = "push_to_talk_stop"
_PUSH_TO_TALK_CANCEL = "push_to_talk_cancel"

_PREFETCH_WAIT_SECONDS = 3.0
"""How long the new vendor session's seed waits for the conversation's history read (the history
client's own timeout): past it the session starts without the earlier messages."""

BrainSessionId = str | Callable[[], str]
"""The brain thread a voice tool's turn goes to: a fixed id, or the line's current conversation
(:attr:`LineConversation.current_id`), read when the turn starts."""


def current_session_id(session_id: BrainSessionId) -> str:
    """The brain session id a turn starting now goes to."""
    return session_id() if callable(session_id) else session_id


def canonical_conversation_id(value: Any) -> str | None:
    """``value`` as a lowercase canonical uuid string, or ``None`` when it is not one."""
    if not isinstance(value, str):
        return None
    try:
        return str(uuid.UUID(value.strip()))
    except ValueError:
        return None


@dataclass
class LineConversation:
    """The conversation one voice line is on. ``id`` is the brain session id of every voice turn
    (D2) and the history conversation id; ``named`` is true when the app named it (an offer that
    continued it, a ``chat_open`` with its id), so it is never announced back."""

    id: str
    named: bool = False
    spoken: bool = False
    """A caller turn happened in it on this line."""
    announced: bool = False

    def current_id(self) -> str:
        return self.id

    def move_to(self, conversation_id: str, *, named: bool) -> None:
        """The line is on ``conversation_id`` from now on. In place: every stage holds this object."""
        self.id = conversation_id
        self.named = named
        self.spoken = False
        self.announced = False

    @property
    def fresh(self) -> bool:
        """Nothing is in it yet: a new conversation the caller has not spoken in."""
        return not self.named and not self.spoken


@dataclass
class ConversationSwitchFrame(SystemFrame):
    """The line moves to another conversation: the realtime service replaces its vendor session
    with one seeded by ``seed`` and forgets the old conversation's recap (``realtime.py``). A
    system frame, so it stays in order with the synthetic cancel before it and the press after."""

    seed: Callable[[], Awaitable[None]] | None = None


@dataclass
class _Target:
    """Where the next press moves the line: a named conversation, or a new one (``None``)."""

    conversation_id: str | None
    messages: asyncio.Task[Sequence[HistoryMessage] | None] | None = field(default=None)


SwitchListener = Callable[[str, str, bool], None]
"""Told ``(old_id, new_id, named)`` when a press moves the line (the runner moves the lost-call
memory and ends the old conversation's brain session)."""

HistorySwitch = Callable[[str, bool], None]
"""Told ``(new_id, named)`` once the switching press is over, so the line's history writer records
into the new conversation from its first client turn."""

ConversationReader = Callable[[str], Awaitable["Sequence[HistoryMessage] | None"]]
"""Reads a named conversation's messages as the caller: ``None`` when it is not the caller's."""

SeedFactory = Callable[
    [Callable[[], Awaitable[Sequence["HistoryMessage"]]]], Callable[[], Awaitable[None]]
]
"""Builds a vendor session seed from a provider of the conversation's earlier messages."""

BrainSeeder = Callable[[str, Sequence["HistoryMessage"]], Awaitable[None]]
"""Gives the brain thread of a named conversation its earlier messages (a no-op on a live one)."""


class ChatBoundaryProcessor(FrameProcessor):
    """Takes ``chat_open``/``chat_close`` and moves the line at the next press (module docstring).

    Placed between VAD and the push-to-talk turn signal (``pipeline.build_pipeline``), so a press
    it moves the line for is preceded, in order, by the synthetic cancel and the switch frame."""

    def __init__(
        self,
        conversation: LineConversation,
        *,
        read_conversation: ConversationReader | None = None,
        seed_factory: SeedFactory | None = None,
        seed_brain: BrainSeeder | None = None,
        on_switch: SwitchListener | None = None,
        on_history_switch: HistorySwitch | None = None,
        gate_reset: Callable[[], None] | None = None,
        call_flow: ConversationRecorder | None = None,
    ) -> None:
        super().__init__()
        self._conversation = conversation
        self._read_conversation = read_conversation
        self._seed_factory = seed_factory
        self._seed_brain = seed_brain
        self._on_switch = on_switch
        self._on_history_switch = on_history_switch
        self._gate_reset = gate_reset
        self._call_flow = call_flow
        self._pending: _Target | None = None
        self._history_due: tuple[str, bool] | None = None
        self._tasks: set[asyncio.Task[Any]] = set()
        self._moving = False
        self._held_back: list[tuple[Frame, FrameDirection]] = []

    @property
    def conversation(self) -> LineConversation:
        return self._conversation

    @property
    def pending(self) -> str | None:
        """Where the next press moves the line: ``"new"``, a conversation id, or ``None``."""
        if self._pending is None:
            return None
        return self._pending.conversation_id or "new"

    # --- frames -----------------------------------------------------------------------------

    async def process_frame(self, frame: Frame, direction: FrameDirection) -> None:
        await super().process_frame(frame, direction)
        if self._moving and isinstance(frame, InputAudioRawFrame):
            # The caller's audio arrives on the transport's own task and could overtake the press
            # while the move is being sent ahead of it: held back, and sent right after the press.
            self._held_back.append((frame, direction))
            return
        if isinstance(frame, RTVIClientMessageFrame):
            if frame.type == CHAT_OPEN_TYPE:
                self._chat_opened(frame.data)
                return
            if frame.type == CHAT_CLOSE_TYPE:
                self._chat_closed()
                return
            if frame.type == _PUSH_TO_TALK_START and self._pending is not None:
                self._moving = True
                try:
                    await self._move(direction)
                    await self.push_frame(frame, direction)
                    while self._held_back:
                        held, held_direction = self._held_back.pop(0)
                        await self.push_frame(held, held_direction)
                finally:
                    # No await between the last look at the held-back audio and this.
                    self._moving = False
                    self._held_back.clear()
                return
            if frame.type in (_PUSH_TO_TALK_STOP, _PUSH_TO_TALK_CANCEL):
                self._switch_history()
                if frame.type == _PUSH_TO_TALK_STOP:
                    await self.push_frame(frame, direction)
                    await self._caller_spoke()
                    return
        await self.push_frame(frame, direction)

    # --- boundaries -------------------------------------------------------------------------

    def _chat_opened(self, data: Any) -> None:
        named = data.get("conversation_id") if isinstance(data, dict) else None
        if named is None:
            self._end_current("open")
            return
        conversation_id = canonical_conversation_id(named)
        if conversation_id is None:
            # Not an id: nothing caller-identifying is logged, only that it was refused.
            self._flow("chat_boundary", kind="open", outcome="malformed")
            return
        if conversation_id == self._conversation.id:
            self._pending = None
            self._flow("chat_boundary", kind="open", outcome="current")
            return
        if self._pending is not None and self._pending.conversation_id == conversation_id:
            return
        self._cancel_prefetch()
        self._pending = _Target(conversation_id, self._prefetch(conversation_id))
        self._flow("chat_boundary", kind="open", outcome="pending")

    def _chat_closed(self) -> None:
        self._end_current("close")

    def _end_current(self, kind: str) -> None:
        """The line's next press starts a new conversation, unless the one it is on is new."""
        self._cancel_prefetch()
        if self._conversation.fresh:
            self._pending = None
            self._flow("chat_boundary", kind=kind, outcome="current")
            return
        self._pending = _Target(None)
        self._flow("chat_boundary", kind=kind, outcome="pending")

    def _prefetch(
        self, conversation_id: str
    ) -> asyncio.Task[Sequence[HistoryMessage] | None] | None:
        if self._read_conversation is None:
            return None
        try:
            return self.create_task(self._read(conversation_id))
        except Exception as exc:  # before the pipeline started: nothing to read with
            logger.warning("chat boundary: history not read (%s)", type(exc).__name__)
            return None

    async def _read(self, conversation_id: str) -> Sequence[HistoryMessage] | None:
        assert self._read_conversation is not None
        try:
            return await self._read_conversation(conversation_id)
        except Exception as exc:  # noqa: BLE001 -- the move goes ahead without the messages
            logger.warning("chat boundary: history read failed (%s)", type(exc).__name__)
            return ()

    def _cancel_prefetch(self) -> None:
        if self._pending is not None and self._pending.messages is not None:
            self._pending.messages.cancel()

    # --- the move ---------------------------------------------------------------------------

    async def _move(self, direction: FrameDirection) -> None:
        target, self._pending = self._pending, None
        assert target is not None
        named = target.conversation_id is not None
        messages: Sequence[HistoryMessage] = ()
        if target.messages is not None and target.messages.done():
            read = None if target.messages.cancelled() else target.messages.result()
            if read is None:
                # Not the caller's conversation (or gone): the line starts a new one instead, and
                # tells the app its id. Never recorded into an id squoot_be refused.
                named = False
            else:
                messages = read
        old = self._conversation.id
        new = target.conversation_id if named and target.conversation_id else str(uuid.uuid4())
        # Drop everything the old exchange still has running, exactly as closing the sheet does.
        await self.push_frame(
            RTVIClientMessageFrame(
                msg_id=f"chat-move-{uuid.uuid4().hex}", type=_PUSH_TO_TALK_CANCEL, data=None
            ),
            direction,
        )
        self._conversation.move_to(new, named=named)
        if self._gate_reset is not None:
            # The old conversation's gate is not this one's: its card comes down.
            self._gate_reset()
        provider = self._messages_provider(target, named, messages)
        seed = self._seed_factory(provider) if self._seed_factory is not None else None
        await self.push_frame(ConversationSwitchFrame(seed=seed), direction)
        self._history_due = (new, named)
        if named and self._seed_brain is not None:
            self._spawn(self._seed_named(new, provider))
        if self._on_switch is not None:
            self._on_switch(old, new, named)
        self._flow("conversation_switched", named=named, messages=len(messages))

    def _messages_provider(
        self, target: _Target, named: bool, messages: Sequence[HistoryMessage]
    ) -> Callable[[], Awaitable[Sequence[HistoryMessage]]]:
        task = target.messages if named else None

        async def _provide() -> Sequence[HistoryMessage]:
            if messages or task is None:
                return messages
            with contextlib.suppress(Exception, asyncio.CancelledError):
                read = await asyncio.wait_for(asyncio.shield(task), _PREFETCH_WAIT_SECONDS)
                return read or ()
            return ()

        return _provide

    async def _seed_named(
        self, conversation_id: str, provider: Callable[[], Awaitable[Sequence[HistoryMessage]]]
    ) -> None:
        assert self._seed_brain is not None
        messages = await provider()
        if messages:
            with contextlib.suppress(Exception):
                await self._seed_brain(conversation_id, messages)

    def _switch_history(self) -> None:
        """The switching press is over (released or cancelled): from here the
        history writer records into the new conversation. Not before, so the old conversation's
        reply the move cut off is still recorded as the old conversation's."""
        if self._history_due is None:
            return
        new, named = self._history_due
        self._history_due = None
        if self._on_history_switch is not None:
            self._on_history_switch(new, named)

    async def _caller_spoke(self) -> None:
        conversation = self._conversation
        conversation.spoken = True
        if conversation.named or conversation.announced:
            return
        conversation.announced = True
        self._flow("conversation_started")
        await self.push_frame(
            RTVIServerMessageFrame(
                data={
                    "type": CONVERSATION_STARTED_MESSAGE_TYPE,
                    "conversation_id": conversation.id,
                }
            ),
            FrameDirection.DOWNSTREAM,
        )

    # --- plumbing ---------------------------------------------------------------------------

    def _spawn(self, coro: Awaitable[None]) -> None:
        try:
            task = self.create_task(coro)  # type: ignore[arg-type]
        except Exception as exc:
            logger.warning("chat boundary: task not started (%s)", type(exc).__name__)
            return
        self._tasks.add(task)
        task.add_done_callback(self._tasks.discard)

    def _flow(self, event: str, **fields: Any) -> None:
        if self._call_flow is not None:
            self._call_flow.flow(event, **fields)
