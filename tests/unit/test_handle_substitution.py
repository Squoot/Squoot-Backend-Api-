"""TC-023/TC-024 (FR-017, FR-020, INV-003) — the outbound handle-substitution seam (T-5a, #119).

TC-023 is the real assertion: every enumerated identifier is replaced by a handle before a record
reaches a model vendor. TC-024 is the REQUIRED positive control (see the module's own warning in
the issue): it proves the detector TC-023 relies on actually fires, by disabling substitution and
showing the identifiers DO leak through the same assertion helper. An absence check with no
positive control is indistinguishable from one whose code path never runs.
"""

from __future__ import annotations

from concierge.tools.handles import IDENTIFIER_FIELDS, InMemoryHandleStore, conversation_id_of

CONFIG_A = {"configurable": {"thread_id": "user1:sessionA"}}
CONFIG_B = {"configurable": {"thread_id": "user2:sessionB"}}

# One record carrying every identifier kind enumerated in the issue, plus two speakable fields
# that must survive untouched (A-5/A-6): business_name, staff_name.
RECORD_WITH_EVERY_IDENTIFIER = {
    "business_id": "biz_9",
    "location_id": "loc_9",
    "staff_id": "staff_9",
    "booking_ref": "SQ_0042",
    "appointment_id": "appt_9",
    "rescheduled_from_ref": "SQ_0001",
    "waitlist_entry_id": "wl_9",
    "hold_id": "hold_9",
    "business_name": "Tester Salon",
    "staff_name": "Geoffrey",
}


def _identifier_values() -> set[str]:
    return {RECORD_WITH_EVERY_IDENTIFIER[field] for field in IDENTIFIER_FIELDS}


async def test_tc023_every_enumerated_identifier_becomes_a_handle() -> None:
    """FR-017/INV-003: none of the enumerated identifier values survive substitution."""
    store = InMemoryHandleStore()
    conversation_id = conversation_id_of(CONFIG_A)

    substituted = await store.substitute(conversation_id, RECORD_WITH_EVERY_IDENTIFIER)

    leaked = _identifier_values() & set(substituted.values())
    assert not leaked, f"identifier(s) reached the vendor-bound record unsubstituted: {leaked}"

    for field in IDENTIFIER_FIELDS:
        assert substituted[field] != RECORD_WITH_EVERY_IDENTIFIER[field]
        assert substituted[field].startswith("h_")

    # A-5/A-6: speakable fields pass through unaltered — substituting these would break
    # greet-by-name, which the product depends on.
    assert substituted["business_name"] == "Tester Salon"
    assert substituted["staff_name"] == "Geoffrey"


async def test_tc023_handle_resolves_back_to_the_identifier_it_stands_for() -> None:
    """The store records enough to be resolved (T-5b's job) — proven here as a round trip only,
    never wired into a tool argument by this task.
    """
    store = InMemoryHandleStore()
    conversation_id = conversation_id_of(CONFIG_A)

    substituted = await store.substitute(conversation_id, RECORD_WITH_EVERY_IDENTIFIER)

    for field in IDENTIFIER_FIELDS:
        resolved = await store.resolve(conversation_id, substituted[field])
        assert resolved == RECORD_WITH_EVERY_IDENTIFIER[field]


async def test_fr020_a_handle_does_not_resolve_in_a_different_conversation() -> None:
    """FR-020: a handle is scoped to the conversation that issued it."""
    store = InMemoryHandleStore()
    conversation_a = conversation_id_of(CONFIG_A)
    conversation_b = conversation_id_of(CONFIG_B)

    substituted = await store.substitute(conversation_a, RECORD_WITH_EVERY_IDENTIFIER)
    handle = substituted["booking_ref"]

    assert await store.resolve(conversation_a, handle) == "SQ_0042"
    assert await store.resolve(conversation_b, handle) is None


async def test_tc024_positive_control_identifiers_leak_when_substitution_is_bypassed() -> None:
    """TC-024: prove the TC-023 assertion actually fires, by disabling substitution.

    Sending the raw ``model_dump`` output — the shape a record has before this task's seam runs —
    through the exact same leak-detection assertion TC-023 uses. It must FAIL to find no leak,
    i.e. the leak must be found, or TC-023 passing would mean nothing: the code path it exercises
    would never actually have been reached.
    """
    unsubstituted = dict(RECORD_WITH_EVERY_IDENTIFIER)  # substitution bypassed entirely

    leaked = _identifier_values() & set(unsubstituted.values())
    assert leaked == _identifier_values(), (
        "positive control failed to observe a leak — the TC-023 detector would never fire"
    )
