"""The verified caller identity — travels OUT-OF-BAND, never as an LLM argument.

The LLM never holds identity or enforces permissions (locked security invariant). The concierge
acts on behalf of a signed-in user; that user's scoped ``Principal`` is injected into the LangGraph
``RunnableConfig`` and read by tool wrappers. Capability functions enforce RBAC + data scoping on it.

Shape mirrors the backend client-JWT claim set (``squoot_be`` ``authtoken.RoleSet`` /
``tenancy.Caller``): a user id, and business memberships with a staff role. See
``docs/ARCHITECTURE.md §4``.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import IntEnum, StrEnum


class StaffRole(IntEnum):
    """Backend role privilege order — lower is MORE privileged (matches ``tenancy.Role``).

    These four values and their ORDER are a backend contract, not a local choice: they are the
    ``role smallint`` stored on ``business_members`` (``squoot_be`` ``schema.dbml``: "1=owner,
    2=superadmin, 3=admin, 4=staff") and parsed straight off the token by
    ``api.auth.principal_from_claims``. A mismatch here does not fail loudly — it silently
    RENAMES the caller's authority, so a real Staff member (4) would be read as whatever this
    enum happens to call 4.

    This set replaced an earlier Owner/Manager/Staff/Receptionist scheme (``tenancy.go``: "Manager
    renumbers to Admin, Staff keeps its name at a new position, Superadmin is a brand new tier, and
    Receptionist is retired (merged into Staff)"). Every existing row was remapped by ``squoot_be``
    migration 000074, so the old numbering exists nowhere but in stale copies of this enum.

    ``test_staff_role_matches_backend_encoding`` pins this against the backend's stated encoding, so
    the next rename fails there rather than inside an authorization branch.
    """

    OWNER = 1
    SUPERADMIN = 2
    ADMIN = 3
    STAFF = 4


class PrincipalMode(StrEnum):
    """Which context the token was issued for (matches ``authtoken.RoleSet.Mode``).

    The backend scopes a token to one mode at issue time, and a client-mode token deliberately
    carries no business memberships at all — so that a leaked one cannot reveal business_id or
    staff_role data outside the mode it was minted for. That is a backend guarantee this service
    re-checks rather than assumes (see ``api.auth.principal_from_claims``).
    """

    CLIENT = "client"
    BUSINESS = "business"


@dataclass(frozen=True)
class BusinessMembership:
    business_id: str
    staff_role: StaffRole


@dataclass(frozen=True)
class Principal:
    """A verified caller. Built from the signed-in user's session, not from anything the LLM says."""

    user_id: str
    # Populated only for a business-mode token; empty for a pure client-mode caller.
    businesses: tuple[BusinessMembership, ...] = field(default_factory=tuple)
    # The user-scoped bearer token to forward to the backend/MCP (P2). Absent while stubbing.
    access_token: str | None = None
    # The caller's given name, for addressing them by it. OFTEN ABSENT, and the absence is normal:
    # `squoot_be`'s client JWT (authtoken.Claims) carries uid/typ/roles/sid and no name at all, so
    # today this is populated only when a token happens to include one. Every consumer must degrade
    # to a nameless greeting rather than treat a name as guaranteed.
    #
    # Display only — never an identity or authorization input. `user_id` is the identity; this is
    # what to call the person. It must not be used to look anything up, and nothing may branch on
    # it beyond the wording of a sentence.
    display_name: str | None = None
    # Which context the token was issued for. Defaults to the least-privileged mode so a claim set
    # that omits it can never be read as business authority.
    mode: PrincipalMode = PrincipalMode.CLIENT
    # Attenuated scopes the delegation token grants (ADR-0008), e.g. ``bookings:write``. Empty means
    # the token predates scoping, NOT that everything is permitted — see :meth:`has_scope`.
    scopes: frozenset[str] = field(default_factory=frozenset)

    def is_member(self, business_id: str) -> bool:
        return any(m.business_id == business_id for m in self.businesses)

    def has_scope(self, scope: str) -> bool:
        """Whether the delegation token grants ``scope``.

        Absent scopes read as "granted" on purpose, and only for now: the backend does not mint
        ``scopes`` yet (B2 is specified, not built), so treating an empty set as a blanket denial
        would refuse every real request the moment verification is switched on. The backend
        authorizes each call independently regardless (ADR-0008), so this is an attenuation layer
        rather than the only one. Tighten to fail-closed once squoot_be always populates the claim.
        """
        return not self.scopes or scope in self.scopes

    def has_role(self, business_id: str, minimum: StaffRole) -> bool:
        """True if the caller is a member of ``business_id`` at ``minimum`` privilege or higher."""
        return any(
            m.business_id == business_id and m.staff_role <= minimum for m in self.businesses
        )


# Key under which the Principal is stored in the LangGraph RunnableConfig's ``configurable`` map.
PRINCIPAL_CONFIG_KEY = "principal"
