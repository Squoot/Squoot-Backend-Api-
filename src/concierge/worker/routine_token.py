"""The routine ``Principal`` from Go's routine-token route (concierge-agent-parity INV-002, A7;
companions/contracts.md §5, §7).

``HttpRoutineTokenSource.principal_for(user_id, routine, job_id)`` calls
``POST /v1/concierge/routine-token`` with the worker's own service secret
(``X-Concierge-Service-Secret``, ``routine_service_secret``) and turns Go's answer into a
read-only client-mode ``Principal`` for exactly that user, carrying the token as its
``access_token``. The capability code forwards it as ``Authorization: Bearer`` like a live turn's
token; the model never sees it.

- ``200``: the ``Principal``. An answer with no ``access_token`` raises (the job retries).
- ``404`` user gone / ``403`` refused: ``RoutineTokenRefused`` (``user_gone`` / ``token_refused``),
  recorded as a skip, never retried (§7).
- ``401`` (bad or missing secret), any other status, or no answer: ``RoutineTokenFailed``, so the
  job fails and SQS retries it into the DLQ, where the alarm is.
- No secret or no backend URL: ``RoutineTokenNotConfigured``, before any request is made.
  ``lambda_entry.build_deps`` refuses to build a non-stub worker without one, so this is the
  backstop, not the gate.

A token is fetched per job and never cached (one user, 15 minutes, INV-004).
"""

from __future__ import annotations

import json
from typing import TYPE_CHECKING

from concierge.tools.principal import Principal, PrincipalMode
from concierge.worker.push import SERVICE_SECRET_HEADER
from concierge.worker.runner import ROUTINE_SCOPES, RoutineTokenRefused

if TYPE_CHECKING:
    from concierge.config import Settings
    from concierge.tools.backend_http import Transport
    from concierge.worker.jobs import Routine

ROUTINE_TOKEN_PATH = "/v1/concierge/routine-token"


class RoutineTokenNotConfigured(RuntimeError):
    """No service secret or no backend URL: no token was asked for."""


class RoutineTokenFailed(RuntimeError):
    """Go answered with an auth error, a fault or nonsense, or did not answer: retry the job."""


class HttpRoutineTokenSource:
    """``POST {base_url}/v1/concierge/routine-token`` over the ``Transport`` seam of
    ``tools/backend_http.py``, so a test substitutes the socket and nothing else."""

    def __init__(
        self,
        base_url: str,
        secret: str,
        *,
        transport: Transport | None = None,
        timeout_seconds: float = 5.0,
    ) -> None:
        self._url = f"{base_url.rstrip('/')}{ROUTINE_TOKEN_PATH}" if base_url else ""
        self._secret = secret
        self._timeout = timeout_seconds
        if transport is None:
            from concierge.tools.backend_http import HttpxTransport

            transport = HttpxTransport()
        self._transport = transport

    @property
    def configured(self) -> bool:
        return bool(self._secret and self._url)

    @classmethod
    def from_settings(
        cls, settings: Settings, *, transport: Transport | None = None
    ) -> HttpRoutineTokenSource:
        return cls(
            settings.backend_base_url,
            settings.routine_service_secret,
            transport=transport,
            timeout_seconds=settings.backend_timeout_seconds,
        )

    async def principal_for(self, user_id: str, routine: Routine, job_id: str) -> Principal:
        if not self.configured:
            raise RoutineTokenNotConfigured(
                "the routine token needs a backend URL and a service secret"
            )
        try:
            status, body = await self._transport.request(
                "POST",
                self._url,
                headers={SERVICE_SECRET_HEADER: self._secret},
                # routine and job_id are for Go's audit log only (§5).
                json={"user_id": user_id, "routine": routine.value, "job_id": job_id},
                timeout=self._timeout,
            )
        except Exception as exc:
            raise RoutineTokenFailed(f"routine token got no answer ({type(exc).__name__})") from exc
        if status == 404:
            raise RoutineTokenRefused("user_gone")
        if status == 403:
            raise RoutineTokenRefused("token_refused")
        if status != 200:
            raise RoutineTokenFailed(f"routine token answered {status}")
        try:
            parsed = json.loads(body or b"{}")
        except ValueError:
            parsed = None
        token = parsed.get("access_token") if isinstance(parsed, dict) else None
        if not isinstance(token, str) or not token:
            raise RoutineTokenFailed("routine token answer carried no access_token")
        return Principal(
            user_id=user_id,
            access_token=token,
            mode=PrincipalMode.CLIENT,
            scopes=ROUTINE_SCOPES,
        )


__all__ = [
    "ROUTINE_TOKEN_PATH",
    "HttpRoutineTokenSource",
    "RoutineTokenFailed",
    "RoutineTokenNotConfigured",
]
