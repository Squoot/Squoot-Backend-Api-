# Squoot concierge — ARM64 to match the ECS Fargate (Graviton) task platform used by squoot_IaC.
#
# Three entrypoints (api/worker/voice), selected by BUILD TARGET rather than by command on a shared
# image (#13 resolves docs/DEPLOYMENT.md's former "one image, multiple entrypoints" vs "voice built
# with the `voice` group so api/worker stay slim" contradiction — the latter half is what actually
# holds: `pipecat-ai[...]` and its media stack are heavy and api/worker have no business paying for
# them). `api` and `worker` share one slim runtime stage (base dependency set only); `voice` is a
# separate runtime stage layered on top with the `voice` extra installed, so its dependencies never
# land in the images ECS runs for text/proactive traffic.
#
# A fourth target, `worker-lambda`, is the proactive worker as an AWS Lambda container image
# (ADR-0015): the same locked base dependencies plus the `lambda` extra (`awslambdaric`, the Lambda
# Runtime Interface Client), which lands in that image only.
#
# Build one target at a time, e.g.:
#   docker build --platform linux/arm64 --target api   -t squoot/agents:api-<sha>   .
#   docker build --platform linux/arm64 --target worker -t squoot/agents:worker-<sha> .
#   docker build --platform linux/arm64 --target voice  -t squoot/agents:voice-<sha>  .
#   docker build --platform linux/arm64 --provenance=false --target worker-lambda \
#     -t squoot/agents:worker-lambda-<sha> .
FROM --platform=linux/arm64 python:3.12-slim AS base-build
COPY --from=ghcr.io/astral-sh/uv:latest /uv /usr/local/bin/uv
ENV UV_COMPILE_BYTECODE=1 UV_LINK_MODE=copy
WORKDIR /app
COPY pyproject.toml uv.lock ./
# Install exactly the locked versions into a local venv (no dev deps in the image). `--frozen` is
# load-bearing: resolving fresh here shipped a newer pipecat-ai than the one CI tested, and an
# override that no longer matched its signature left every failed voice tool call open forever.
RUN uv sync --frozen --no-dev --no-install-project
COPY src ./src

FROM --platform=linux/arm64 python:3.12-slim AS base-runtime
WORKDIR /app
COPY --from=base-build /app /app
# Unbuffered: stdout off a TTY is block-buffered, so uvicorn's access lines and anything else on
# stdout reach the log driver kilobytes late, or never if the task dies. On 2026-10-08 the dev
# agents task had logged nothing for 19 hours after startup.
ENV PATH="/app/.venv/bin:$PATH" PYTHONPATH="/app/src" PYTHONUNBUFFERED=1

# --- api: text concierge (svc_agents) -----------------------------------------------------------
FROM base-runtime AS api
EXPOSE 8080
# Health: GET /healthz. Served by uvicorn.
# Keep-alive 120 s, not uvicorn's 5 s (brain-voice-warm-path FR-026): an idle inbound connection
# outlives its callers' idle timeout (the Go voice gateway's brain client, ~60 s), so a gateway
# POST /v1/chat is never written onto a connection this server has just closed.
CMD ["uvicorn", "concierge.api:app", "--host", "0.0.0.0", "--port", "8080", "--timeout-keep-alive", "120"]

# --- worker: proactive background runtime (svc_workers) -----------------------------------------
FROM base-runtime AS worker
CMD ["python", "-m", "concierge.worker"]

# --- worker-lambda: proactive worker on AWS Lambda (concierge-worker, ADR-0015) ----------------
# Built on base-build, so the base dependency set is the same locked one api/worker run; the sync
# only ADDS the `lambda` extra. Its own runtime stage (like voice) rather than FROM base-runtime, so
# the venv ships once, not twice: copying a superset venv over base-runtime's would duplicate it in
# a second layer and inflate every cold start's image pull.
FROM base-build AS worker-lambda-build
RUN uv sync --frozen --no-dev --extra lambda --no-install-project

FROM --platform=linux/arm64 python:3.12-slim AS worker-lambda
WORKDIR /app
COPY --from=worker-lambda-build /app /app
# Unbuffered for the same reason as base-runtime: a frozen or reclaimed instance must not take its
# last log lines with it.
ENV PATH="/app/.venv/bin:$PATH" PYTHONPATH="/app/src" PYTHONUNBUFFERED=1
# The Runtime Interface Client polls the Lambda Runtime API and calls the handler named in CMD.
# Lambda's filesystem is read-only outside /tmp; bytecode is already compiled at build
# (UV_COMPILE_BYTECODE=1), so nothing needs to write next to the code.
ENTRYPOINT ["python", "-m", "awslambdaric"]
CMD ["concierge.worker.lambda_entry.handler"]

# --- voice: Pipecat + OpenAI Realtime (svc_voice, P3, ADR-0014) ---------------------------------
# Own build stage, NOT layered on base-runtime's installed venv: it re-syncs with the `voice`
# extra so pipecat-ai/aiortc/silero land only here.
FROM --platform=linux/arm64 python:3.12-slim AS voice-build
COPY --from=ghcr.io/astral-sh/uv:latest /uv /usr/local/bin/uv
ENV UV_COMPILE_BYTECODE=1 UV_LINK_MODE=copy
WORKDIR /app
COPY pyproject.toml uv.lock ./
RUN uv sync --frozen --no-dev --extra voice --no-install-project
COPY src ./src

FROM --platform=linux/arm64 python:3.12-slim AS voice
WORKDIR /app
COPY --from=voice-build /app /app
# Unbuffered for the same reason as base-runtime.
ENV PATH="/app/.venv/bin:$PATH" PYTHONPATH="/app/src" PYTHONUNBUFFERED=1
# TCP: HTTP signaling (/healthz, /webrtc/offer). UDP: WebRTC media (SmallWebRTC/aiortc RTP/RTCP +
# STUN) — needs a wide ephemeral range, not a single port; squoot_IaC's NLB/security-group config
# picks the actual range (DEPLOYMENT.md item 11), this just documents that TCP alone is not enough.
EXPOSE 8080/tcp
EXPOSE 10000-10100/udp
# Health: GET /healthz. Served by uvicorn.
CMD ["uvicorn", "concierge.transport.runner:app", "--host", "0.0.0.0", "--port", "8080"]
