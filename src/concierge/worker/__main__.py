"""Entrypoint for ``python -m concierge.worker`` — the Dockerfile ``worker`` target's CMD.

The proactive worker itself is a documented seam, not a running service (see
``concierge/worker/__init__.py`` and ADR-0015, which moves its runtime to Lambda; ``svc_workers``
is the fallback). Until the queue-consumer loop is built, this entrypoint must exist and behave
predictably rather than crash-loop under ECS: it logs a clear "not implemented yet" message and
exits **0** so the container is not mistaken for a healthy, running consumer by anything watching
process/exit status.
"""

from __future__ import annotations

import logging
import sys

logger = logging.getLogger(__name__)


def main() -> int:
    """Log the worker's not-yet-implemented status and return a clean exit code.

    Exit 0 (not a failure code) is deliberate: this is documented, expected fast-follow status,
    not an error. A non-zero exit would make ECS treat every task launch as a crash and retry
    forever, which is exactly the crash-loop behavior this entrypoint exists to avoid.
    """
    logging.basicConfig(level="INFO")
    logger.warning(
        "concierge.worker is not implemented yet (see docs/adr/0015-proactive-worker-on-lambda.md "
        "and ARCHITECTURE.md §6c) — it depends on Go publishing booking events and on the Go "
        "routine-token and suggestion-push routes, none of which exists yet (APNs push itself "
        "does). Exiting cleanly; do not schedule svc_workers against this image expecting a "
        "running consumer."
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
