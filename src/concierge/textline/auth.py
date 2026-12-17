"""Who is typing: the caller's bearer, checked with squoot_be (``GET /v1/auth/me``), cached.

The text channel takes the client's own access token, the one the app sends every squoot_be call
with. It never asks for a voice permission (``POST /v1/voice/permission`` reserves a lease and, at
one line per caller, would evict Home's voice line), so nothing here is a voice credential.

squoot_be has no claims-only route; ``GET /v1/auth/me`` is the cheapest one behind its
``auth.Authenticate`` and answers the account's ``id``. A 200 makes that id the caller, cross-checked
against the token's own (unverified) ``sub``/``uid`` when it carries one; a 401/403 refuses the
caller. The answer is cached by the token's SHA-256 until the token's ``exp`` or five minutes,
whichever is first, so one message per turn costs squoot_be one profile read per token per five
minutes. A token whose ``exp`` has passed is refused without asking.

Nothing here logs a token, a user id or a claim: only status codes and exception types.
"""

from __future__ import annotations

import base64
import hashlib
import json
import logging
import time
from collections import OrderedDict
from collections.abc import Callable
from typing import Any

import httpx

__all__ = ["AuthUnavailable", "BearerValidator", "TextUnauthorized"]

logger = logging.getLogger(__name__)

_MAX_CACHE_SECONDS = 300.0
_MAX_CACHED_TOKENS = 10_000


class TextUnauthorized(Exception):
    """The bearer is missing, expired or refused by squoot_be."""


class AuthUnavailable(Exception):
    """squoot_be could not be asked (unreachable, 5xx, a body that is not the contract's)."""


def _claims(token: str) -> dict[str, Any]:
    """The token's payload, read WITHOUT verifying it: only to bound the cache and cross-check the
    id squoot_be verified. Empty when it is not a JWT."""
    parts = token.split(".")
    if len(parts) != 3:
        return {}
    payload = parts[1] + "=" * (-len(parts[1]) % 4)
    try:
        decoded = json.loads(base64.urlsafe_b64decode(payload.encode()))
    except (ValueError, TypeError):
        return {}
    return decoded if isinstance(decoded, dict) else {}


class BearerValidator:
    """Validates a client bearer against squoot_be. Built once per process (the voice
    ``lifespan``) and closed once, like the history client beside it."""

    def __init__(
        self,
        base_url: str,
        *,
        client: httpx.AsyncClient | None = None,
        timeout_seconds: float = 3.0,
        max_cache_seconds: float = _MAX_CACHE_SECONDS,
        clock: Callable[[], float] = time.time,
    ) -> None:
        self._owns_client = client is None
        self._client = client or httpx.AsyncClient(timeout=httpx.Timeout(timeout_seconds))
        self._base_url = base_url.rstrip("/")
        self._max_cache_seconds = max_cache_seconds
        self._clock = clock
        self._cache: OrderedDict[str, tuple[str, float]] = OrderedDict()

    async def validate(self, token: str) -> str:
        """The caller's user id. Raises :class:`TextUnauthorized` or :class:`AuthUnavailable`."""
        if not token:
            raise TextUnauthorized
        now = self._clock()
        claims = _claims(token)
        exp = claims.get("exp")
        expires_at = float(exp) if isinstance(exp, int | float) else None
        if expires_at is not None and expires_at <= now:
            raise TextUnauthorized
        key = hashlib.sha256(token.encode()).hexdigest()
        cached = self._cache.get(key)
        if cached is not None:
            user_id, until = cached
            if until > now:
                self._cache.move_to_end(key)
                return user_id
            del self._cache[key]
        if not self._base_url:
            raise AuthUnavailable("no squoot_be URL")
        try:
            response = await self._client.get(
                f"{self._base_url}/v1/auth/me", headers={"Authorization": f"Bearer {token}"}
            )
        except httpx.HTTPError as exc:
            logger.warning("text channel: bearer check got no answer (%s)", type(exc).__name__)
            raise AuthUnavailable(type(exc).__name__) from None
        if response.status_code in (401, 403):
            raise TextUnauthorized
        if not response.is_success:
            logger.warning("text channel: bearer check answered %d", response.status_code)
            raise AuthUnavailable(str(response.status_code))
        try:
            body = response.json()
        except ValueError:
            raise AuthUnavailable("body") from None
        account = body.get("id") if isinstance(body, dict) else None
        if not isinstance(account, str) or not account:
            raise AuthUnavailable("body")
        user_id = account
        claimed = claims.get("sub") or claims.get("uid")
        if isinstance(claimed, str) and claimed and claimed != user_id:
            # squoot_be verified a different account than the token names: never act on either.
            logger.warning("text channel: bearer subject does not match its account")
            raise TextUnauthorized
        until = now + self._max_cache_seconds
        if expires_at is not None:
            until = min(until, expires_at)
        self._cache[key] = (user_id, until)
        while len(self._cache) > _MAX_CACHED_TOKENS:
            self._cache.popitem(last=False)
        return user_id

    async def aclose(self) -> None:
        if self._owns_client:
            await self._client.aclose()
