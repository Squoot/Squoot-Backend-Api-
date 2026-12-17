#!/usr/bin/env bash
# Run the voice service as a NATIVE macOS process, not a container.
#
# WHY NOT A CONTAINER
# -------------------
# WebRTC signalling crosses a Docker bridge network fine. Media does not.
#
# Inside a bridge network the container's only address is its private one, so every ICE
# candidate it offers points somewhere the browser cannot route to. The offer is accepted, the
# SDP answer applies, and then every candidate pair fails:
#
#     Check CandidatePair(('172.21.0.4', 47546) -> ('192.168.0.29', 61552)) ... IN_PROGRESS
#     connection: failed
#
# `network_mode: host` is the textbook fix and it does NOT work on macOS: Docker's "host"
# network is the Linux VM's, not the Mac's, so the service binds a port inside the VM that the
# browser cannot reach — the ICE failure is traded for the service vanishing.
#
# Run natively and the candidates are the Mac's own interfaces, which the browser already uses.
#
# Usage:
#     ./scripts/run-voice-host.sh            # foreground, ctrl-C to stop
#     PORT=8190 ./scripts/run-voice-host.sh  # a different port
#
# Everything else (brain, client, Go backend) stays in Docker — only the media path needs this.

set -euo pipefail

cd "$(dirname "${BASH_SOURCE[0]}")/.."

PORT="${PORT:-8190}"
# The brain published by docker-compose.unstubbed.yml. A native process reaches it on the host
# port, not by compose service name.
BRAIN_URL="${CONCIERGE_BRAIN_BASE_URL:-http://localhost:8191}"
# Speech-vendor key (OpenAI Realtime) and model routing. Kept in the main checkout,
# which is where the gitignored local scaffolding lives.
ENV_FILE="${ENV_FILE:-../../../.env.local}"

if [ ! -r "$ENV_FILE" ]; then
  echo "cannot read $ENV_FILE — the voice stage fails fast without the speech keys" >&2
  exit 1
fi

# Refuse rather than fight for the port: another voice process (or the container) already bound
# there is the single most confusing failure here, because signalling still answers on the old
# one and the changes you just made appear to do nothing.
if lsof -nP -iTCP:"$PORT" -sTCP:LISTEN >/dev/null 2>&1; then
  echo "port $PORT is already in use:" >&2
  lsof -nP -iTCP:"$PORT" -sTCP:LISTEN | tail -n +1 >&2
  echo "stop it first (docker compose -f docker-compose.unstubbed.yml stop voice, or kill the pid)" >&2
  exit 1
fi

set -a
# shellcheck disable=SC1090
. "$ENV_FILE"
set +a

export CONCIERGE_ENV=dev
export CONCIERGE_LOG_LEVEL=DEBUG
export CONCIERGE_VOICE_ENABLED=true
export CONCIERGE_BRAIN_BASE_URL="$BRAIN_URL"
export CONCIERGE_VOICE_MAX_SESSION_SECONDS=300

echo "voice → :$PORT   brain → $BRAIN_URL"
exec uv run --extra voice uvicorn concierge.transport.runner:app --host 0.0.0.0 --port "$PORT"
