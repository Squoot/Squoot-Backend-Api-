# Demo Runbook — AI Concierge (P1 text path)

> How to boot the P1 text concierge locally and drive one conversation turn. This exercises
> everything up to the model call — auth, SSE streaming, graph wiring, the confirm gate — against
> stub tools. It does **not** prove a live Bedrock response: see §2, the Bedrock account gate is a
> hard blocker until the Anthropic use-case form is filed. `docs/ARCHITECTURE.md` / `PHASING.md` for
> what "P1" covers.

---

## 1. Prerequisites

```bash
uv sync --extra dev
cp .env.example .env
```

Dev works with **every `.env` value left empty** — `CONCIERGE_ENV=dev` (the `.env.example` default)
exempts the process from the required-config checks (`config/__init__.py`
`_require_non_dev_values`), the checkpointer falls back to an in-memory saver, and
`CONCIERGE_USE_STUB_TOOLS=true` keeps tools off the (nonexistent) real backend. You only need to
edit `.env` for the specific things you're testing (Bedrock, durable sessions, Langfuse — below).

## 2. Hard blocker: the Bedrock account gate

**Every Claude model on Bedrock is account-gated** until the Anthropic use-case form is filed for
this AWS account. Until then, the graph reasons and routes correctly but the model call itself
fails, and the operator always sees the **same generic event** on `/v1/chat`, regardless of cause:

```
event: error
data: {"message": "the concierge hit an error on this turn"}
```

The real cause is only in the server log (`_stream_turn` logs it via `logger.exception` before
degrading the SSE event — see `src/concierge/api/__init__.py`). Three distinct causes produce this
same wire output, in the order you're likely to hit them:

1. **`CONCIERGE_BEDROCK_MODEL_FAST` / `_DEEP` left empty** (the `.env.example` default) — fails
   before any AWS call, logged as `concierge.brain.model.ModelConfigError: no Bedrock model
   configured for the fast tier`. This is what you'll see out of the box.
2. **No AWS credentials resolvable locally** — logged as a botocore credential error (e.g.
   `NoCredentialsError`), once model IDs are set but no credentials/profile are available.
3. **The account-gate itself, once both of the above are fixed** — logged as
   `botocore.errorfactory.ResourceNotFoundException` from the `ConverseStream` call (verified
   locally: with valid credentials and a `us.anthropic.*` profile ID, the account gate — or a
   retired model version — surfaces this exact exception). This is the one that clears once the
   Anthropic use-case form is filed.

All three degrade identically on the wire; check the log to tell them apart.

**To unblock:** file the Anthropic use-case form for the AWS account (Bedrock console → model
access), then set real inference profile IDs:

```bash
CONCIERGE_BEDROCK_MODEL_FAST=us.anthropic.claude-<fast-model>-v1:0
CONCIERGE_BEDROCK_MODEL_DEEP=us.anthropic.claude-<deep-model>-v1:0
```

These **must** be cross-region inference profile IDs (`us.anthropic.*`), not base model IDs —
Bedrock rejects on-demand invocation of current Claude models with an opaque 400 (ADR-0010).

Until the form clears, treat the `error` event at the model call as the **expected** demo outcome
and narrate accordingly — everything before it (auth, streaming, tool-call routing into the gate)
is real and worth showing.

## 3. Run

```bash
uv run uvicorn concierge.api:app --port 8080
```

```bash
curl -s http://localhost:8080/healthz
# {"status":"ok"}
```

Mint a dev JWT (unsigned — accepted only because no `CONCIERGE_DELEGATION_TOKEN_SECRET` is set, which
selects the dev verifier; the service refuses to start that way outside dev/test):

```bash
TOKEN=$(uv run python scripts/mint_demo_jwt.py --sub demo-user)
```

Add a business membership if the turn needs staff-side tools:

```bash
TOKEN=$(uv run python scripts/mint_demo_jwt.py --sub demo-user --business-id biz_salon_1 --role OWNER)
```

To demo the **real** auth boundary (ADR-0013), set a secret and mint a signed delegation token of
the shape squoot_be will produce. The same unsigned token above then correctly 401s:

```bash
export CONCIERGE_DELEGATION_TOKEN_SECRET=$(python3 -c 'import secrets; print(secrets.token_hex(32))')
TOKEN=$(uv run python scripts/mint_demo_jwt.py --sub demo-user --secret "$CONCIERGE_DELEGATION_TOKEN_SECRET")
```

## 4. Chat: one turn, then a confirmation

`ChatRequest` (`src/concierge/api/events.py`) takes a `session_id` plus **exactly one** of
`message` or `confirm`.

**(a) A message turn:**

```bash
curl -N -s http://localhost:8080/v1/chat \
  -H "Authorization: Bearer $TOKEN" \
  -H "Content-Type: application/json" \
  -d '{"session_id": "demo-1", "message": "book me a haircut with Geoffrey Friday at 2pm"}'
```

**(b) Answering a pending confirmation** (a card tap sends `{"confirmed": true}` — same
`session_id`, so it resumes the paused graph run rather than starting a new one):

```bash
curl -N -s http://localhost:8080/v1/chat \
  -H "Authorization: Bearer $TOKEN" \
  -H "Content-Type: application/json" \
  -d '{"session_id": "demo-1", "confirm": {"confirmed": true}}'
```

Expect these SSE event kinds, in roughly this order (`EventType` in `events.py`):

| Event | When |
|---|---|
| `token` | streamed model output, sentence-by-sentence |
| `tool_activity` | a tool started running (drives the voice stage's spoken ack; here it's just a marker) |
| `action` | a structured card — `show_provider`, `show_slot`, `confirm_booking`, or `booking_result` |
| `confirm` | the graph paused at the gate; same payload as the `confirm_booking` action, for the voice bridge |
| `done` | the turn finished (interrupted-and-waiting counts as finished) |
| `error` | the turn failed — see §2 for the expected pre-form failure mode |

## 5. Optional: durable sessions (Redis)

Without `CONCIERGE_REDIS_URL` set, the checkpointer is in-memory — a server restart drops any
conversation paused at a pending confirmation. For a durable demo:

```bash
docker run -d -p 16379:6379 redis/redis-stack-server:latest
```

```bash
CONCIERGE_REDIS_URL=redis://localhost:16379
```

**Plain Redis (`redis:7`) or plain ElastiCache will not work** — `langgraph-checkpoint-redis`
stores checkpoints as Redis JSON and queries them via `FT.SEARCH`, which requires the RediSearch
module that ships in `redis-stack-server` but not in OSS Redis. This is a known gap for the real
deployment too (`docs/DEPLOYMENT.md` — the ElastiCache engine currently provisioned lacks
RediSearch; MemoryDB or a self-managed Redis Stack image are the candidates).

## 6. Pre-demo smoke checklist

- [ ] `GET /healthz` returns `{"status": "ok"}`
- [ ] A message turn streams `token` events (or, pre-Bedrock-form, degrades cleanly to a single
      `error` event — confirm that's what you see, not a hang or a raw 500)
- [ ] A read-tool turn (e.g. "find me a salon nearby") produces a `tool_activity` event followed by
      a `show_provider` or `show_slot` `action` card
- [ ] A write-tool turn (e.g. booking) pauses: a `confirm_booking` `action` **and** a `confirm`
      event, with nothing booked yet (`StubBackend` has no side effect until confirmed)
- [ ] Resuming with `{"confirm": {"confirmed": true}}` on the **same `session_id`** produces a
      `booking_result` `action` card — the hold → confirm → booking round trip
- [ ] If `CONCIERGE_LANGFUSE_PUBLIC_KEY` / `CONCIERGE_LANGFUSE_SECRET_KEY` are set, the turn shows
      up as a trace in the Langfuse Cloud project (ADR-0011); if unset, tracing is silently off —
      confirm that's the intended demo state before assuming a trace will appear
