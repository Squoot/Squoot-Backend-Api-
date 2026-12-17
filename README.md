# squoot_AI

The **AI concierge** — a voice-and-text booking assistant embedded in the Squoot iOS client. A user
can talk or type ("book me a haircut with Geoffrey Friday at 2pm") and the concierge discovers
providers, checks availability, books, reschedules, cancels, and manages a waitlist by calling real
backend actions, then answers back in text and/or voice.

This is the **one Python service** in an otherwise all-Go platform.

## Status

The concierge service is implemented and deployed: the LangGraph agent, its backend tools, the
voice front, evals, CI and Docker.

## Start here

- [`docs/ARCHITECTURE.md`](docs/ARCHITECTURE.md) — the design + how the two conflicting plan docs are reconciled.
- [`docs/TOOL-CONTRACTS.md`](docs/TOOL-CONTRACTS.md) — the tool/capability seam to the backend.
- [`docs/PHASING.md`](docs/PHASING.md) — milestones and sequencing vs the backend.
- [`CONVENTIONS.md`](CONVENTIONS.md) — conventions.

## Quickstart

```bash
uv sync --extra dev            # install
cp .env.example .env           # then keep CONCIERGE_USE_STUB_TOOLS=true for now
uv run pytest -q               # run the tests
uv run uvicorn concierge.api:app --port 8080   # GET /healthz
```
