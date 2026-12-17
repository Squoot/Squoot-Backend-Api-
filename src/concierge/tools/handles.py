"""The vendor-boundary handle store (FR-017/FR-020, INV-003).

**What this closes.** Every read tool ends its outbound path with a single
``[x.model_dump(mode="json") ...]`` expression (``tools/__init__.py``) — the exact point where a
typed backend record becomes the dict the model receives. This module inserts a substitution pass
at that seam: every field on the enumerated identifier list is replaced with an opaque handle
before the dict leaves the process. ``business_name``/``staff_name`` are deliberately untouched
(A-5/A-6 of the feature spec) — they are speakable, not identifiers, and substituting them would
break greet-by-name.

**Scope of this module (T-5a, #119).** Outbound only: issuing handles and substituting them into
records on the way to a vendor. Resolving a handle the model later supplies back to its identifier
(FR-019/FR-021, the inbound tool-argument seam) is T-5b (#120) and deliberately not implemented
here beyond the read-side primitive (:meth:`HandleStore.resolve`) that T-5b calls into — no tool
argument in this codebase is rewritten by this module.

**Out of scope by design (D-9/A-7, not touched here).** The confirmation gate's internal record
path (``ToolMessage.artifact`` on the ``hold_*``/``confirm_hold`` tool messages, read only by the
API layer to render a booking card) is exempt from substitution — it never reaches a vendor, so
substituting it would only make the gate harder to reason about for no privacy gain. This module
has no reach into that path.

**Not exempt: ``ToolMessage.content`` on the post-commit reply.** T-6 (#109) found this the hard
way (TC-044/TC-051): ``brain/graph.py``'s ``confirm`` node used to build its post-commit
``ToolMessage.content`` straight from the same real record as ``.artifact`` — but ``.content`` IS
model-visible text, replayed to the vendor on every later turn, so it must go through this
module's ``substitute`` the same as any read tool's outbound seam. ``.artifact`` keeps the real
record; only ``.content`` is substituted.

**Conversation scope (FR-020).** A handle is meaningless outside the conversation that minted it.
This reuses the graph's own thread identity (``memory.thread_id`` /
``RunnableConfig["configurable"]["thread_id"]``, read the same way ``brain/graph.py::_thread_id``
already does) rather than inventing a second notion of "conversation" — there is exactly one
identity for a conversation in this codebase and it is that thread id.

**Storage (the decision this task must record).** Backed by Redis when
``settings.redis_url`` is set, in-process otherwise — the same fallback rule
``memory.checkpointer`` already uses, for the same reason: dev must work with no Redis, and a
deployed environment already requires one. A checkpointed table is *not* reopening feature #77's
masking hole: #77's masking is an export-stage Langfuse hook that never touches Redis at all
(``observability/masking.py``), so it has nothing to say about a Redis-resident table. The actual
control that bounds this table's retention is the same one that already bounds every other piece
of durable conversation state: ``settings.conversation_ttl_minutes`` (validated > 0,
``config/__init__.py``), applied here as a Redis key ``EXPIRE`` on every write — a handle entry can
outlive neither the conversation's own checkpoint nor, worse, disappear before it (FR-021b: a
handle issued before an interrupt must still resolve after resume, so its TTL must be at least as
long as the checkpoint's). Using the *same* setting keeps the two lifetimes from drifting apart
instead of inventing a second, independently-tunable expiry that could end up shorter than the
checkpoint it needs to outlive.

Handles are per-(conversation, identifier) stable: substituting the same identifier twice in one
conversation yields the same handle, so the model sees one consistent token for "this booking"
across turns rather than a fresh one every call.
"""

from __future__ import annotations

import hashlib
from typing import TYPE_CHECKING, Protocol

if TYPE_CHECKING:
    from langchain_core.runnables import RunnableConfig

# The enumerated identifier fields (FR-017's boundary is a list, not a heuristic) — verified
# against tools/contracts.py at the time this was written: Provider.business_id/.location_id;
# Slot.location_id/.staff_id; Booking.booking_ref/.business_id/.location_id/.rescheduled_from_ref;
# WaitlistEntry.waitlist_entry_id/.business_id; Hold.hold_id/.business_id/.booking_ref.
# `business_name`/`staff_name` are deliberately absent — speakable, not identifiers (A-5/A-6).
IDENTIFIER_FIELDS = frozenset(
    {
        "business_id",
        "location_id",
        "staff_id",
        "booking_ref",
        "appointment_id",
        "rescheduled_from_ref",
        "waitlist_entry_id",
        "hold_id",
    }
)

# The caller's own calendar items (concierge-calendar-write INV-002, INV-007): the item, the
# calendar it is in and one occurrence of a repeating item. Substituted on the way out like the
# fields above, but kept OFF ``IDENTIFIER_FIELDS`` on purpose: that list's inbound resolver passes
# a raw (unprefixed) value through, and a calendar write must not. A calendar write resolves
# these with :func:`resolve_strict` only.
CALENDAR_IDENTIFIER_FIELDS = frozenset({"item_id", "calendar_id", "recurrence_id"})

# Values the app draws but the model must not read: a venue logo's URL carries the business id
# in its path (dev search, 2026-12-01). Substituted on the way out like an identifier and resolved
# back only for a card (`api._CardReads.resolve`); never an input to any tool.
DISPLAY_FIELDS = frozenset({"logo_url"})

# Every field the outbound seam substitutes.
HANDLED_FIELDS = IDENTIFIER_FIELDS | CALENDAR_IDENTIFIER_FIELDS | DISPLAY_FIELDS

_HANDLE_PREFIX = "h_"


def conversation_id_of(config: RunnableConfig) -> str:
    """The FR-020 scope key for a handle: the graph's own thread id, nothing invented.

    Deliberately the same read ``brain/graph.py::_thread_id`` already performs
    (``config["configurable"]["thread_id"]``, fail-closed when absent) — duplicated here rather
    than imported from ``graph`` because ``tools`` must not depend on ``brain`` (the tool catalog
    is built before/independently of the graph in tests, and a tools→brain import would invert
    that). Both reads must stay in lockstep by construction: this docstring is the tripwire for
    whoever next changes one without the other.
    """
    thread_id = (config or {}).get("configurable", {}).get("thread_id")
    if not isinstance(thread_id, str) or not thread_id:
        raise ValueError("no thread_id in config — cannot scope a handle to a conversation")
    return thread_id


def _handle_for(conversation_id: str, field: str, value: str) -> str:
    """Derive a stable, opaque handle for one (conversation, field, value) triple.

    Deterministic (a hash, not a random token) so the same identifier substituted twice in one
    conversation — e.g. the same ``business_id`` appearing in a search result and later in a
    booking — produces the same handle both times without a lookup, while still being namespaced
    by conversation (FR-020): the same identifier in a different conversation hashes differently
    because the conversation id is part of the digest input. Not a security boundary on its own
    (a handle is not a secret) — the store's conversation-scoped lookup is what actually enforces
    FR-020 when T-5b resolves it back.
    """
    digest = hashlib.sha256(f"{conversation_id}\x00{field}\x00{value}".encode()).hexdigest()[:24]
    return f"{_HANDLE_PREFIX}{digest}"


def looks_like_a_handle(value: object) -> bool:
    """Whether ``value`` carries the prefix this module stamps on every handle it issues.

    The single definition of "is this a handle", so the resolver and its callers cannot drift
    apart on the question. A ``True`` here means the value must resolve or the call fails
    (FR-021); a ``False`` means it is not this boundary's business and passes through to the
    capability — see :func:`resolve_identifier_args` for why that is the specified behaviour and
    not a weakening.
    """
    return isinstance(value, str) and value.startswith(_HANDLE_PREFIX)


class HandleStore(Protocol):
    """Issue-and-record, and look up — the outbound and inbound halves of the vendor boundary.

    ``substitute`` is the outbound seam (T-5a, #119): every enumerated identifier in a record
    leaving this process becomes a handle. ``resolve`` is the inbound seam (T-5b, #120,
    FR-019/FR-021/FR-021b), wired into tool arguments by :func:`resolve_identifier_args` below —
    every tool argument named on :data:`IDENTIFIER_FIELDS` is resolved back to the real identifier
    before the capability it feeds ever sees it.
    """

    async def substitute(self, conversation_id: str, record: dict) -> dict:
        """Return a copy of ``record`` with every :data:`HANDLED_FIELDS` value replaced by a
        handle scoped to ``conversation_id``, recording the mapping so it can later be resolved.

        Non-identifier fields (including ``business_name``/``staff_name``) pass through unchanged.
        A field that is ``None`` or absent is left as-is — there is nothing to substitute.
        """
        ...

    async def resolve(self, conversation_id: str, handle: str) -> str | None:
        """Return the identifier ``handle`` stands for within ``conversation_id``, or ``None``.

        ``None`` covers both "never issued" and "issued in a different conversation" — T-5b
        (FR-020/FR-021) must fail the tool call the same way for both rather than distinguishing
        them, since distinguishing would let a caller probe for another conversation's handles.
        """
        ...

    async def forget(self, conversation_id: str) -> None:
        """Drop every handle issued in ``conversation_id``: the conversation is over and nothing
        will resolve them again (a background run's throwaway thread, concierge-agent-parity
        INV-004). A store whose entries already expire may treat this as a no-op."""
        ...


class UnresolvableHandle(Exception):
    """Raised by :func:`resolve_identifier_args` when a tool argument names a handle the store
    cannot resolve (FR-021). Caught at the tool wrapper — the same layer that turns
    ``BackendError``/``ToolDisabledError`` into text for the model (``tools/__init__.py``) — never
    allowed to propagate to the graph, and never allowed to fall through with the raw handle string
    standing in for a real identifier.
    """

    def __init__(self, field: str, handle: str) -> None:
        self.field = field
        self.handle = handle
        super().__init__(
            f"the value supplied for {field!r} ({handle!r}) does not resolve to anything in this "
            "conversation — it was never issued here, or belongs to a different one"
        )


async def resolve_identifier_args(
    store: HandleStore, conversation_id: str, args: dict[str, object]
) -> dict[str, object]:
    """Return a copy of ``args`` with every :data:`IDENTIFIER_FIELDS`-named argument resolved from
    a handle back to the real identifier the capability layer needs (FR-019).

    The single call site every tool wrapper that takes an identifier-shaped argument
    (``business_id``, ``location_id``, ``booking_ref``) routes through, mirroring
    ``_substitute_all``'s role on the outbound side.

    **Only a value carrying this module's own ``h_`` prefix is treated as a handle.** A prefixed
    value that does not resolve fails the call (FR-021); anything else passes through untouched to
    the capability, where the front door authorizes it against the outbound token's subject.

    That boundary is deliberate, and an earlier draft of this function got it wrong by refusing
    every unrecognised value:

    - FR-021 is written over *handles* — "fail a tool call supplying a **handle** it cannot
      resolve" — as are FR-019 and TC-028 ("a handle that was **never issued**"). Nothing in the
      spec states a rule over arbitrary strings.
    - SC-007 requires the gate to commit the same booking "with handles in force **as it does
      without them**". Refusing every raw identifier makes the without-handles path unreachable,
      so the strict reading contradicts a success criterion.
    - Refusing a raw identifier here protects INV-003 not at all. INV-003 is an *outbound* absence
      — a vendor must not receive an identifier — and this seam runs inbound, model to backend. A
      raw id arriving here is either a hallucination (the backend answers not-found, already a
      distinguishable failure under FR-011/FR-012), evidence the outbound boundary leaked (which
      TC-044/045 catch, not this check), or a value the caller spoke aloud, which the vendor
      already heard by the caller's own act.
    - A foreign identifier is the front door's to refuse (A-1, S-4): the backend authorizes each
      request against the token's subject and the concierge does not re-implement that.

    The prefix is a lookup on a shape this service itself emitted, not a guess about whether a
    string "looks like an id" — classification stays mechanical.

    Raises :class:`UnresolvableHandle` on the first argument that fails to resolve — the caller
    (a tool wrapper) turns that into a same-shape-as-``_require_scope`` refusal string rather than
    letting it reach the backend or raise past the tool boundary.

    A handle resolves only under the field it was issued for: one issued for ``business_id`` and
    supplied as ``staff_id`` raises :class:`UnresolvableHandle` too. No lookup is added for that —
    the handle is a digest over its field, recomputed here.

    A ``None`` or absent argument is left alone — an optional identifier the model chose not to
    supply (e.g. ``location_id`` on a single-location business) is not a failure to resolve.
    """
    out = dict(args)
    for field in IDENTIFIER_FIELDS:
        value = out.get(field)
        if not isinstance(value, str) or not value:
            continue
        if not looks_like_a_handle(value):
            continue
        resolved = await store.resolve(conversation_id, value)
        # The field a handle was issued for is part of its digest, so a handle supplied under any
        # other field (a business's as ``staff_id``) is refused exactly as an unknown one is:
        # forwarding it would send one kind of identifier to the backend as another.
        if resolved is None or _handle_for(conversation_id, field, resolved) != value:
            raise UnresolvableHandle(field, value)
        out[field] = resolved
    return out


async def resolve_strict(
    store: HandleStore, conversation_id: str, value: object, *, field: str | None = None
) -> str | None:
    """The real identifier behind ``value``, only when ``value`` is a handle ``store`` issued in
    ``conversation_id`` — else ``None`` (concierge-calendar-write INV-007).

    Unlike :func:`resolve_identifier_args` nothing passes through: a raw id, a made-up handle,
    another conversation's handle, an empty or non-string value all come back ``None``, and the
    caller (a calendar write) refuses without sending anything. Only the store is consulted; no
    request is made. With ``field``, the handle must also have been issued for that field (an
    item's handle given as a calendar is refused), the digest recomputed as in
    :func:`resolve_identifier_args`.
    """
    if not looks_like_a_handle(value) or not isinstance(value, str):
        return None
    resolved = await store.resolve(conversation_id, value)
    if not isinstance(resolved, str) or not resolved:
        return None
    if field is not None and _handle_for(conversation_id, field, resolved) != value:
        return None
    return resolved


class InMemoryHandleStore:
    """Process-local store — dev fallback, same rule as ``memory.checkpointer``'s in-memory saver.

    Holds no state across a restart, so FR-021b (resolve across an interrupt/resume replay) only
    holds within one process lifetime here — acceptable for the same reason
    ``memory.checkpointer``'s in-memory branch is: a deployed environment always sets
    ``redis_url`` and gets :class:`RedisHandleStore` instead.
    """

    def __init__(self) -> None:
        self._table: dict[str, str] = {}

    async def substitute(self, conversation_id: str, record: dict) -> dict:
        out = dict(record)
        for field in HANDLED_FIELDS:
            value = out.get(field)
            if not isinstance(value, str) or not value:
                continue
            handle = _handle_for(conversation_id, field, value)
            self._table[f"{conversation_id}\x00{handle}"] = value
            out[field] = handle
        return out

    async def resolve(self, conversation_id: str, handle: str) -> str | None:
        return self._table.get(f"{conversation_id}\x00{handle}")

    async def forget(self, conversation_id: str) -> None:
        # Entries never expire here, so a process that runs many short conversations (a warm
        # worker instance) must drop each one's handles when it ends, or the table only grows.
        prefix = f"{conversation_id}\x00"
        for key in [k for k in self._table if k.startswith(prefix)]:
            del self._table[key]


class RedisHandleStore:
    """Redis-backed store — what a deployed environment actually runs on.

    Each mapping is one Redis key, ``handle:{conversation_id}:{handle}`` -> identifier, with
    ``EXPIRE`` set to ``ttl_seconds`` on every write (refreshed on each substitution, mirroring
    ``memory.checkpointer``'s ``refresh_on_read`` for the same reason: a long-lived active
    conversation should not have its handles expire out from under it mid-call). ``ttl_seconds``
    must come from ``settings.conversation_ttl_minutes`` — see the module docstring for why this
    reuses that setting rather than defining a second one.
    """

    def __init__(self, redis_client: object, ttl_seconds: int) -> None:
        if ttl_seconds <= 0:
            # Mirrors config's own fail-fast posture (INV-003/FR-009 of the earlier PII-egress
            # feature): a non-positive TTL here would mean "never expires", which is exactly the
            # unbounded-retention shape the checkpointer's own validation already refuses to allow.
            raise ValueError("ttl_seconds must be > 0 — a handle store must not retain forever")
        self._redis = redis_client
        self._ttl_seconds = ttl_seconds

    def _key(self, conversation_id: str, handle: str) -> str:
        return f"handle:{conversation_id}:{handle}"

    async def substitute(self, conversation_id: str, record: dict) -> dict:
        out = dict(record)
        for field in HANDLED_FIELDS:
            value = out.get(field)
            if not isinstance(value, str) or not value:
                continue
            handle = _handle_for(conversation_id, field, value)
            await self._redis.set(  # type: ignore[attr-defined]
                self._key(conversation_id, handle), value, ex=self._ttl_seconds
            )
            out[field] = handle
        return out

    async def resolve(self, conversation_id: str, handle: str) -> str | None:
        raw = await self._redis.get(self._key(conversation_id, handle))  # type: ignore[attr-defined]
        if raw is None:
            return None
        return raw.decode() if isinstance(raw, bytes) else raw

    async def forget(self, conversation_id: str) -> None:
        """A no-op: every key here already lapses after ``ttl_seconds``. Deleting them would take
        a ``SCAN`` over the whole keyspace for each conversation, a cost the expiry makes moot."""
        del conversation_id


_default_store: HandleStore | None = None


def get_handle_store() -> HandleStore:
    """The process-wide store, built once and reused — same shape as ``memory.checkpointer``'s
    fallback rule: Redis when ``settings.redis_url`` is set, in-process otherwise.

    Cached at module level rather than rebuilt per call: a fresh ``InMemoryHandleStore`` on every
    call would silently forget every handle it had just issued, and a fresh Redis client per call
    would repeat the anti-pattern the transport layer's own docstring warns against ("shared
    clients are built once in the lifespan and stashed on app.state; never rebuild them per
    connection") for a client this module owns instead.
    """
    global _default_store
    if _default_store is not None:
        return _default_store

    from concierge.config import get_settings

    settings = get_settings()
    if not settings.redis_url:
        _default_store = InMemoryHandleStore()
        return _default_store

    import redis.asyncio as redis_asyncio

    client = redis_asyncio.from_url(settings.redis_url)
    ttl_seconds = settings.conversation_ttl_minutes * 60
    _default_store = RedisHandleStore(client, ttl_seconds)
    return _default_store
