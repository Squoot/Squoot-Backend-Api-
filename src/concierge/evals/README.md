# Concierge eval harness

Runs the concierge's real LangGraph brain — real tool catalog, real confirm gate, real system
prompt — against a committed set of scripted multi-turn conversations, and checks the outcome with
structural assertions instead of comparing transcripts. It exists because the confirm gate makes
wrong reasoning *safe* but not *useful*: a brain that never books anything passes every other test
in this repo. This is the one that catches a booking assistant that stops booking.

Only the backend (`StubBackend`, no network) and the model (a scripted or real `model_factory`)
are substituted — see `runner.py`'s module docstring for the substitution contract, and
`src/concierge/brain/graph.py`'s own docstring for why the confirm gate is structural, not
prompt-enforced.

## The command

```bash
uv run python -m concierge.evals --repetitions K [--scenario NAME | --tag TAG ...] [--trace]
uv run python -m concierge.evals report RECORD.json [RECORD2.json ...] --out report.html
uv run python -m concierge.evals spoken RECORD.json [--csv turns.csv]
uv run python -m concierge.evals split --golden v3 [--write]
uv run python -m concierge.evals diff BASELINE.json CANDIDATE.json [--split select]
```

`--repetitions` / `-k` is **required** — there is no default (see "Why no default" below).
Examples:

```bash
# Run the full committed golden set, 5 times each scenario.
uv run python -m concierge.evals --repetitions 5

# Run just one scenario in isolation, 10 times.
uv run python -m concierge.evals --repetitions 10 --scenario happy_booking

# Run the booking scenarios 5 times each, recording every turn, then read it as a page.
uv run python -m concierge.evals --repetitions 5 --tag booking --trace
uv run python -m concierge.evals report src/concierge/evals/run-records/<file>.json --out booking.html
```

It runs against whichever model `concierge.brain.model.build_model` is already configured for
(same config the running service uses) — no separate eval credentials, no `squoot_be` reachable,
no live booking endpoints (FR-002). That is the default, `--backend stub`.

### On Claude through the local CLI (`claude_cli`, local eval/dev only)

With no API-key provider to hand, the brain under test can run on Claude through the local
Claude Code CLI, on the owner's own subscription, exactly as the golden-set judge does:

```bash
CONCIERGE_MODEL_PROVIDER_FAST=claude_cli CONCIERGE_MODEL_PROVIDER_DEEP=claude_cli \
  uv run python -m concierge.evals -k 1 --golden v3 --trace --with spoken,preferences,memory
```

Each model call is one `claude -p` subprocess (`brain/claude_cli_model.py`) with the judge's flags:
no tools of its own, no MCP servers, no saved session, from an empty temporary directory. Tool
calling is done in the prompt: the transcript and the bound tools' schemas go in, a
`{"text", "tool_calls"}` object comes back through `--json-schema`, and becomes the
`AIMessage.tool_calls` the graph routes on. A tool name not in the catalog is retried once, then
the answer falls back to text (a `claude_cli: malformed answer` warning says so).

Settings: `CONCIERGE_CLAUDE_CLI_MODEL_FAST` / `_DEEP` (default `sonnet` both),
`CONCIERGE_CLAUDE_CLI_PATH` (default `claude`), `CONCIERGE_CLAUDE_CLI_TIMEOUT_SECONDS` (180),
`CONCIERGE_CLAUDE_CLI_CONCURRENCY` (4 CLIs at once per process). Settings refuse `claude_cli`
outside a dev env: it is never a deployed configuration. Override a `.env` that routes to another
provider on the command line, as above. Measured 2026-12-12 on BK-06 (k=1): 5 model calls,
~4-5 s each, 24 s for the case. The record's `model_ids` stamp reads the Bedrock ids only, so it
does not tell a `claude_cli` run from a DeepSeek one: note the provider beside the record.

### Exit codes

| Code | Meaning |
| ---- | ------- |
| `0`  | Every scenario passed `pass^k` — every repetition of every scenario passed — and nothing was left behind. |
| `1`  | At least one scenario failed `pass^k` (see the printed report for which, and why), or a real run could not undo something it created. |
| `2`  | Bad invocation — most commonly, `--repetitions` was omitted (argparse's own usage error) — or a `--backend real` run that refused to start (see below), `--trace` with `--backend real`, or a `--tag` no scenario carries. |

## `--tag`: run one group of scenarios

`--tag TAG` runs only the scenarios whose `tags` include `TAG`. Repeat it for several groups
(`--tag cancel --tag reschedule` runs both). It cannot be combined with `--scenario`, and a tag no
scenario carries exits 2. Every golden scenario is in at least one group
(`tests/unit/test_eval_trace_report.py` checks):

| Tag | Scenarios |
| --- | --- |
| `booking` | the caller wants a new booking: `happy_booking`, `named_provider_skips_shortlist`, `book_again_from_history`, `slot_taken_at_commit_offers_nearest`, `infeasible_time_offers_alternative`, `clash_surfaced_before_hold`, `conflict_blocks_hold_offers_fixes`, `ambiguous_confirmation_hold_survives`, `gate_side_question_invents_no_open_days`, `empty_days_are_not_closed_days`, `discovery_shortlist_before_drilldown`, `ask_first_*`, `returning_caller_*`, `dev_call_a_*`, `dev_call_b_*`, `dev_call_d_*` |
| `reschedule` | `reschedule_with_confirm_gate`, `reschedule_into_own_overlapping_slot`, `dev_call_c_move_to_next_day_same_time` |
| `cancel` | `cancel_with_confirm_gate`, `cancel_spoken_answer`, `ownership_refusal` |
| `waitlist` | `waitlist_join_with_confirm_gate` |
| `calendar` | `calendar_*`, `standalone_conflict_scan` |
| `search` | `barber_near_me_by_category`, `named_place_search`, `named_business_search`, `foreign_city_search`, `next_week_search`, `search_with_time_window`, `no_location_asks_for_area`, `location_off_suggests_settings`, `discovery_shortlist_before_drilldown`, `tempted_time_not_offered` |
| `pricing` | `price_total_two_services`, `tempted_price_not_quoted` |

The parity tags (`returning_caller`, `no_consent`, `trap`, `total`) sit alongside these and keep
their meaning (see below).

## `--trace` and `report`: which tools ran, in what order, with what arguments

`--trace` (off by default) adds each repetition, turn by turn, to the run record. Without it the
record is byte-for-byte what it was before the flag existed. With it, every scenario outcome gets a
`traces` field:

```json
{"expected_tool_sequences": [["hold_create_booking"]],
 "repetitions": [{"repetition": 0, "passed": true, "diverged_at_turn": null,
                  "tool_sequence": ["hold_create_booking"],
                  "failures": [{"assertion": "...", "turn": 2, "reason": "...", "subjective": false}],
                  "turns": [{"turn": 1, "kind": "message", "caller": "Book a men's haircut ...",
                             "passes": [{"pass": 1, "tool_calls": [{"name": "hold_create_booking",
                                                                    "args": {"business_id": "biz_salon_1"},
                                                                    "result": ""}]}],
                             "gate": [{"event": "hold_proposed", "detail": "hold_create_booking"},
                                      {"event": "confirm_interrupt", "detail": "Shall I book ...?"}],
                             "reply": "", "model_calls": 1, "prompt_tokens": null, "seconds": 0.41,
                             "failed_assertions": []}]}]}
```

- `passes`: one entry per model call the agent made that turn, with the tool calls it emitted.
  `result` is a gist: a JSON list is counted and its first three items named, prose keeps its
  first 200 characters (a refusal reads in full up to there).
- `gate`: `hold_proposed`, `hold_refused` (with the refusal), `confirm_interrupt` (with the
  read-back), `commit`, `released` (the hold ended without a commit: declined, refused at commit or
  lapsed, with `confirm`'s answer) and `unclear` (the same hold is still open).
- `model_calls` and `prompt_tokens` are counted at the model, as the metrics are; tokens are `null`
  when the model reports none. `seconds` is the turn's wall time.
- `failed_assertions` lists the assertions that failed at that turn. Failures not tied to one turn
  (a whole-trace tool order, say) are in the repetition's `failures`. A script that could not go on
  sets `diverged_at_turn` and keeps the turns before it.
- **Stub data only.** `--trace` with `--backend real` exits 2: a trace holds tool results and
  replies verbatim, so it is only recorded where every value is a `StubBackend` fixture and the
  caller is the fixed fake eval principal. Handles in arguments and results are shown as the stub
  identifier they stand for (as `tool_args` grades them); replies are kept exactly as produced, so a
  handle read out to the caller stays visible as the evidence for that failure.

`report` turns one or more records into one static HTML page (inline CSS, no script, no external
asset; open it in any browser):

```bash
uv run python -m concierge.evals report <record.json> --out report.html
uv run python -m concierge.evals report <baseline.json> <candidate.json> --out diff.html
```

It shows the records, then a summary table per scenario (pass m/k, the tool order its
`tool_sequence` assertions expect, and the most common actual order), then every scenario's
repetitions turn by turn, collapsed unless they failed, with failing turns highlighted. Given several
records it puts them side by side per scenario: the first is the baseline, the last the candidate.
A record made without `--trace` still shows its pass counts. Everything taken from a record is
HTML-escaped.

## `judge calibrate` and `judge score`: does the judge catch real failures?

```bash
# Ask the judge (a real model) for its verdict on every owner verdict.
uv run python -m concierge.evals judge calibrate --verdicts owner.jsonl [--split holdout] [--write]

# Score the verdicts a run record already saved against the same file. No model call.
uv run python -m concierge.evals judge score <record.json> --verdicts owner.jsonl [--split holdout]
```

Owner verdicts are one JSON object per line; `split`, `review_id` and `rep` are optional:

```json
{"case_id": "BK-05", "check_id": "Q09", "verdict": "FAIL", "transcript": "CALLER: …",
 "split": "holdout", "review_id": "L013", "rep": "rep-1"}
```

- `split` (`pilot` / `holdout`, whatever its capitalisation) breaks the table down per split;
  `--split NAME` keeps one split only (holdout is the score that counts, pilot tunes the rubric).
  The built-in reference verdicts carry no split, so `--split` leaves them out.
- Both commands print the agreement table, then the same verdicts with **FAIL as the positive
  class**: `caught`, `missed`, `false flag` and `true pass` (a judge UNKNOWN or NA is counted
  apart), and per check, overall and per split the failure recall (`caught / owner FAIL`) and flag
  precision (`caught / judge FAIL`), each with a Wilson 95% interval, and the pass specificity
  (`true pass / owner PASS`). A rate with nothing to divide by is `n/a (0/0)`, never `0.0`.
- `meets_target` keeps the rule it had (agreement of 0.90 over at least 20 verdicts, 5 of them
  owner FAILs) and adds failure recall of 0.80 (`CALIBRATION_MIN_RECALL`). The line above the
  verdict names whatever is unmet.

`judge score` finds the saved verdict of an owner verdict by `(case_id, rep or transcript,
check_id)`:

- `rep` is the run's id in the record (`rep-0`, `rep-1`, …; repetitions count from 0);
- or `transcript` is the transcript of one of the case's saved runs, compared word for word with
  line endings and spacing set aside. Two repetitions of one case can say the same things; when
  their saved verdicts on the check differ, the verdict is left unscored until `rep` names one;
- given both, `rep` must be one of the runs with that transcript.

A run can hold one check id twice (the case's own criterion and the catalog's rule): the
catalog's is scored, and a note says how many verdicts that decided. A verdict that cannot be
placed is never guessed at: it is listed as unmatched and left out of the table.

## `spoken`: how long each reply is, by what it has to do

```bash
uv run python -m concierge.evals spoken <record.json> [--csv turns.csv]
```

Reads a record written with `--trace` and types every agent turn — `offer` (options or times put
to the caller), `readback` (the turn ends on a held write awaiting a yes), `completion` (the first
reply after a commit), `refusal`, `question`, `other` — then prints, per type, how many turns and
their words and estimated seconds (median, p90, max), the share over the Q01 limit of 30 words,
and the 15 longest turns. `--csv` also writes one row per turn.

Beside the lengths goes the judge's Q09 verdict (tone and brevity), when the record carries one:
per type, how many turns a Q09 FAIL's evidence quotes, which is that type's Q09 FAIL rate.

- Words are counted as the Q01 check counts them. Seconds are `words / 2.5`, an estimate: no audio
  was measured.
- A turn that ends on the confirm gate is measured by the gate's read-back, which is what the
  caller hears there; the model's reply in that turn is not spoken.
- A turn is typed by a recorded fact wherever the record has one (the gate's events, the tools'
  results) and by its wording only otherwise. The rules, and the record fields each one reads, are
  `spoken.py`'s module docstring; the wording rules read English.
- No model call: it reads a finished record. A record made without `--trace` exits 2; one that
  carries no Q09 verdict reports the lengths and says so.

## `--backend real`: the same scenarios, against a real `squoot_be`

```bash
export CONCIERGE_TEST_BACKEND_BASE_URL=https://api.dev.squoot.com
export CONCIERGE_TEST_CALLER_A_TOKEN=...      # the test caller's bearer token
export CONCIERGE_TEST_CALLER_A_USER_ID=...
export CONCIERGE_TEST_EVAL_BUSINESS="..."     # a bookable business on that backend
export CONCIERGE_TEST_EVAL_SERVICE="..."      # one of its services
uv run python -m concierge.evals --repetitions 3 --backend real [--scenario real_book_and_cancel]
```

The first three are the names the live write suite reads. Any of the five missing refuses to start,
naming it.

- **It writes.** A real run books, reschedules, cancels and joins waitlists for the test caller,
  through the hold and confirm routes. It needs Go's `booking-hold-commit` routes on the target.
- **Permitted hosts only.** The base URL's host must be exactly `api.dev.squoot.com`, `localhost` or
  `127.0.0.1`. Anything else (production, a look-alike, an IP) exits 2 before anything is built or any
  request is made.
- **Real scenarios** live in `scenarios_real/`, not the golden set: `real_book_and_cancel`,
  `real_conflict`, `real_reschedule`, `real_waitlist`. They name the business and service with
  `{{business}}` and `{{service}}` (from the two env vars) and the day with `{{date}}`: three days
  from today in the caller's zone, e.g. "Saturday 10 October". That is well outside the backend's
  24 hour cancellation window, so the teardown's cancel is never refused for being too late.
  A scenario with `seed_bookings` is stub-only and refuses to load here. The real wall clock is used.
- **Teardown.** After every repetition, pass or fail, the harness removes what that repetition
  created. Before it starts it reads the caller's bookings and waitlist entries; afterwards, every
  booking that is new and still active is cancelled through a proposal and a commit, and every new
  waitlist entry is deleted (one already gone counts as removed). The caller's own bookings and
  entries are left as found.
- **Teardown failures** never stop the run. Each is recorded in the run record's
  `teardown_failures` as `{"kind": "booking"|"waitlist", "ref", "reason"}`, printed in the report,
  and makes the run exit 1. Whatever is listed may still exist on the backend: remove it by hand.
  The record also stamps `"backend": "stub"|"real"`.

## Why repetitions are required, with no default

The brain is non-deterministic. A golden set run once tells you almost nothing about a
non-deterministic brain — τ-bench (arXiv 2406.12045) is the source for `pass^k`: every one of `k`
repeated runs must succeed, not merely the best of `k`. Their headline number is why this matters
in practice: frontier models scored under 50% on some tasks, and **pass^8 fell below 25% on
retail** where a single run looked like roughly 50%. Consistency, not one-shot capability, is what
breaks — and only repetition exposes that.

`--repetitions` has **no default** on purpose. A default becomes the only value anyone ever
passes, and the moment that happens the metric stops meaning anything — a quick pre-commit sanity
check and a "am I confident enough to swap the model" check want very different `k`, and forcing
one number onto both throws away the reason repetitions exist at all. So the CLI refuses to guess:
omit the flag and you get argparse's usage error and exit code 2, not a silently-defaulted `k=1`.

A scenario is reported passing only when **every** repetition passes; passing some and failing
others is reported `FAILED`, with the `m/k` count shown so an intermittent scenario's partial
success is still visible in a failing report.

## Why evals run out of CI, not as a required check

Evals are neither fast nor deterministic. A required CI check needs both. Running them in CI would
mean either the pipeline is slow and flaky (nondeterministic model output failing an unrelated
PR), or the harness gets stripped down to fit a CI budget until it stops testing anything real. A
red eval on someone else's PR, for a reason that has nothing to do with their change, is exactly
the kind of noise that trains people to ignore CI failures generally — including the ones that
genuinely are gates (ruff, mypy, the deterministic pytest suite).

So the discipline is **run it yourself, before you commit a change that could regress reasoning**,
and the enforcement is a review-checklist item in `.github/pull_request_template.md`, not a status
check: a PR that changes the system prompt, the tool catalog, or the graph must say that an eval
ran and where its result can be read. `tests/unit/test_eval_discipline.py` asserts that checklist
item exists in the template and covers all three (prompt, tool catalog, graph) — see FR-018/A6 and
`_spec/features/eval-harness/references.md`'s "evals run OUT of CI" revision for the fuller
reasoning (this was a deliberate, recorded reversal of an earlier CI-gate plan).

`.github/workflows/ci.yml` has, and must keep, no step that invokes `concierge.evals` or the
golden set — `tests/unit/test_eval_run_command.py::test_ci_workflow_has_no_required_eval_check`
guards this directly.

## Why Pipecat's shipped eval harness (`pipecat/evals/`) was not reused

Pipecat is already an installed dependency (voice, P3) and ships its own harness
(`harness.py`, `judge.py`, `scenario.py`, `suite.py`, `transport.py`) with YAML scenarios, an LLM
judge, and per-event latency budgets — reasonable to ask why it wasn't just pointed at this brain.

The reason is structural, not a matter of taste. Pipecat's harness drives the agent over a
WebSocket transport that *replaces* SmallWebRTC, and asserts on `function_call` events emitted **by
the Pipecat pipeline itself**. That works when the pipeline is what decides to call a tool. Here it
isn't: `src/concierge/transport/pipeline.py` states the invariant plainly — *"nothing in this
module reasons, touches tools, or resolves identity."* This system's tool calls happen inside the
LangGraph brain, behind the SSE boundary (`POST /v1/chat`); voice sees only an opaque
`tool_activity` marker, never the call itself or its arguments. An eval harness that asserts on
pipeline-level function-call events would be asserting on a signal that, for this brain, does not
exist — it would need the brain wired through the pipeline just to be observable, which is the
tail deciding the dog's behaviour.

This harness instead drives the graph directly (`runner.py`) and reads the real trace: the
`AIMessage.tool_calls` the model actually emitted, the hold/gate/commit sequence the graph actually
ran. Structural, deterministic, and it needs nothing running except the graph itself (INV-001,
INV-002).

Pipecat's harness is not wasted engineering — it's the right tool for a **different, later** job:
turn-taking, interruption recovery, and latency budgets on the voice stage, where the pipeline
really is what's under test. `docs/VOICE.md`'s deferred latency work should point at it when that
work happens, rather than hand-rolling voice-stage instrumentation from scratch.

## Run records: where they land, and how to compare two runs

Every run — pass or fail, traced or not — writes one JSON file to
`src/concierge/evals/run-records/` (gitignored: this is local developer evidence, not committed
data — see `records.py`'s module docstring and A8). The path is printed at the end of the run:

```
run record: src/concierge/evals/run-records/2026-08-24T10-00-00Z-a1b2c3d4e5f6.json
```

A record identifies at minimum: a run id, when it started, the repetition count, which scenarios
ran, each scenario's outcome (`passed`, `m/k`), the git commit (best-effort), whether the run was
traced to Langfuse, and any tags.

To compare two recorded runs — no re-run of either — use `concierge.evals.records`:

```python
from pathlib import Path
from concierge.evals.records import read_run_record, compare, format_comparison

before = read_run_record(Path("src/concierge/evals/run-records/<earlier-file>.json"))
after = read_run_record(Path("src/concierge/evals/run-records/<later-file>.json"))
print(format_comparison(compare(before, after)))
```

`list_run_records()` enumerates every record under a directory (oldest first) if you need to find
one by eye rather than by exact filename.

### Audit attempts and label judge checks

```bash
uv run python -m concierge.evals triage record.json --csv audit.csv
uv run --extra labels python -m concierge.evals label export record.json \
  --checks Q09,Q06 --pilot 24 --holdout 24 --seed 357367 --out review.xlsx
uv run python -m concierge.evals label import review.xlsx --out owner-verdicts.jsonl
```

`triage` prints attempt counts by category and failing check. Its optional CSV includes first
failure turns and per-turn latency in seconds when recoverable. Rep indices start at zero and
turns start at one. If an older summary only records how many attempts passed, individual
attempts whose result cannot be determined appear as `UNKNOWN` with a blank category.

Export uses a `--golden --judge --trace` record. The seed fixes the selection and row order.
Sampling keeps cases in one split, prefers an even PASS/FAIL mix in each split, and uses the
catalog judgment when a check ID also has a case-specific judgment on that attempt. The
Baseline Audit and Judge Results sheets are hidden for blind review. Label Queue links to the
recorded dialogue, reference, check wording and fixture facts on Evidence.

Enter the reviewer verdicts, then a final verdict, reason and rubric version. Import emits final
PASS/FAIL rows for `judge calibrate --verdicts` and reads the judge transcript from the source
record. Keep that record available at the path in Meta. If it moves, update `record_path` in Meta
to its new location. The importer verifies the source hash before writing.

### Outcome metrics, capability switches and the parity gate

Each record also carries, per scenario and pooled over the run (concierge-agent-parity FR-014):
pass^k, right action, turns to first hold, holds from history alone, unsupported claims that
reached the caller, verifier corrections, model calls per turn, prompt tokens per turn, and turn
latency P50/P90. `metrics.py`'s module docstring defines each one. Prompt tokens are `null` when the
model reports no usage: they are never estimated.

`--with` switches the Phase 1 capabilities on for one run, and every one it does not name off
(FR-015). The record stamps what the settings read back (`flags`), beside the commit and model ids:

```bash
uv run python -m concierge.evals --repetitions 5                          # baseline, all off
uv run python -m concierge.evals --repetitions 5 --with memory,verifier,skills
uv run python -m concierge.evals compare <baseline.json> <candidate.json> # SC-001..SC-004
uv run python -m concierge.evals compare <base1.json> <base2.json> <candidate.json>
```

`compare` refuses records from different commits, models or backends (exit 2), prints a
PASS / FAIL / N/A verdict per criterion, and exits 0 only when none fails and every record has
k >= 5. The last record is the candidate; several baselines before it sharpen SC-001's noise
estimate (their mean is the baseline). Which scenarios each criterion reads is set by the scenario's `tags`
(`returning_caller`, `no_consent`, `trap`, `total`); `parity.py`'s module docstring has the rules.

### Per-case run diff

```bash
uv run python -m concierge.evals diff baseline.json candidate.json [--md diff.md] [--json diff.json]
```

The command reads two saved runs, prints metadata and lists regressions before fixes with newly
failing check IDs. It reports code and judge check failure counts, model/runtime errors, and
turn latency P50/P90 and median prompt token deltas. A judge model or prompt SHA change produces a
warning because the judge results are incomparable.

Case sets and repetition counts must match (exit 2 for a mismatch). Use `--allow-subset` to compare
only common cases and the first `min(k_baseline, k_candidate)` repetitions. Pass and check counts
exclude a repetition from both sides if either attempt had a model/runtime error. Errors still
count in the error column, and turn metrics cover recorded turns within the selected scope.
Each check counts at most once per attempt, even when several predicates for its catalogue ID fail.
`fixed` means all comparable attempts now pass, `regressed` means they previously all passed,
and `flaky-change` means the pass count changed between two imperfect outcomes. Counts and metrics
that cannot be recovered from the records display `n/a`. A successful diff exits 0, even when it
reports regressions.

### Case split: `tune` / `select` / `test`

```bash
uv run python -m concierge.evals split --golden v3            # print it; exit 1 if stale
uv run python -m concierge.evals split --golden v3 --write    # write golden/v3/splits.json
uv run python -m concierge.evals -k 5 --golden v3 --split select
uv run python -m concierge.evals report RECORD.json --split test --out test.html
```

`golden/v3/splits.json` is committed. It splits the runnable (`stub_now`) cases about 40/30/30,
stratified by case id prefix (`BK`, `CQ`, `RE`, ...) with a fixed seed, and lists every other
case under `not_runnable` with its status. A group of fewer than three cases cannot be in every
split; `notes` names it. Assignment is sticky: after a re-import, `--write` keeps every case
where it is and places only new cases. `--fresh` deals all of them again, which moves cases
between splits. Do that only on purpose, because it unlocks the test split. `splits.py`'s module
docstring has the algorithm. `--split` on a run combines with `--tag`, `--rubric` and
`--scenario`, and the record gets a `split_<name>` tag.

`tune` is the split a change may be tuned against. `select` decides between candidates. `test`
gives the final number and is scored once.

### How to compare runs

`diff` ends its header with an **Is the difference real?** section: a verdict line for all cases,
then one per split (golden records only, read from their `golden_vN` tag or `--golden`).
`--split NAME` restricts the whole diff to one split. The section reports:

- **pass^k, exact McNemar.** b = cases that went to k/k (`fixed`), c = cases that left k/k
  (`regressed`), two-sided exact p.
- **Attempt pass rate, case-clustered percentile bootstrap.** 10,000 resamples of whole cases
  (`--resamples`, `--seed`, `--alpha`) give a 95% CI for the after-minus-before difference. The
  same draws give a CI for the pass^k rate.
- **Per attempt, exact McNemar.** Attempts are paired by repetition index. Repetitions of one
  case are not independent, so this p-value is optimistic and only a diagnostic.
- **Verdict.** `improved` / `regressed` only when the pass^k McNemar p < alpha and the attempt CI
  excludes 0 in the same direction. Otherwise `no detectable difference at alpha=0.05`. The
  counts are on the same line.

Rules:

1. Compare like with like: the same cases, the same k and the same graders (judge model and
   prompt SHA). `diff` refuses different case sets or k without `--allow-subset`, and warns on a
   judge change.
2. Run A/A first. Two records of the same commit, model and graders must read `no detectable
   difference`. The two 2026-12-14 baselines (80 vs 83 pass^3) do. `diff A.json --aa` is only an
   identity smoke check (a record against itself: p=1, CI 0). It does not measure noise.
3. Decide on `select` (`--split select`, k >= 5). Report `test` once, for the final number.
   Never tune on `test`.
4. Pass counts leave out a repetition that was a model/runtime error on either side, so k/k is
   over the valid attempts. A case with no valid pair is left out and counted.

### Langfuse grouping

If `CONCIERGE_LANGFUSE_*` keys are set, every repetition's graph invocation in a run shares one
Langfuse `session_id` (the run's id), via the same `configure_tracing()` / `callbacks()` /
`trace_metadata()` seam `api/__init__.py` uses for production traffic — so a run's traces group
into one readable object in Langfuse, and its local record and its Langfuse session share an id.
With no keys set, `configure_tracing()` is a documented no-op: the run still executes and is still
recorded locally (`traced: false` in the record) — nothing about the harness depends on Langfuse
being configured.

### Pulling Langfuse traces back (`langfuse`)

Langfuse Cloud removed its v1 list endpoints (`/api/public/traces`, `/observations`, `/sessions`) on
2026-11-16. `langfuse_pull.py` reads only `GET /api/public/v2/observations` and groups the rows by
`traceId` — one trace is one caller turn. It takes the keys from the environment alone
(`LANGFUSE_PUBLIC_KEY`, `LANGFUSE_SECRET_KEY`, `LANGFUSE_BASE_URL` or `LANGFUSE_HOST`), never
prints them, and makes no write call.

```bash
# Last 7 days: traces/<trace_id>.jsonl (one row per observation) and summary.json
uv run python -m concierge.evals langfuse pull --since 7d --out /tmp/lf-pull
uv run python -m concierge.evals langfuse pull --since 24h --session <SESSION_ID> --out /tmp/lf-session

# One session as a timeline: turn -> agent passes -> gate + tools -> confirm -> outcome
uv run python -m concierge.evals langfuse session <SESSION_ID> --since 30d
uv run python -m concierge.evals langfuse session <SESSION_ID> --from-dir /tmp/lf-pull   # offline
```

- `--since` is required for `pull` and is a duration (`30m`, `24h`, `7d`, `2w`) or an ISO date-time;
  `--until` closes the window (default: now). `session` looks back `30d` by default — a call can
  be older than the window being pulled — and says so when it finds nothing.
- `summary.json` holds traces, sessions, a per-name table (count, type, errors, latency and
  time-to-first-token P50/P90), error counts by observation and by trace, and token totals;
  `sessions_detail` lists each session with its tools, so one with a `hold_*` tool is one `grep` away.
- `input` and `output` are neither requested nor written unless `--with-io` is passed. Where the
  masking hook is on they are `[REDACTED]` anyway (all 4,035 observations of `squoot-dev` on
  2026-12-14), so the flag adds nothing there. The `metadata` group is never requested.
- A session is read in two requests: `sessionId` matches root spans only, so the roots are found
  first and their traces fetched by id in batches of 50.
- `pull` refuses an `--out` directory that already holds traces, so two windows never mix in one
  `summary.json`. Exit codes: `0` done, `1` Langfuse refused the request or the session is empty,
  `2` bad invocation, missing keys or an unusable directory.
- What a trace cannot say: the caller's words, the tool arguments and results, and what the caller
  answered at the gate. Those live in the conversation log (`observability/conversation_log.py`),
  not in Langfuse. Traces older than the trace-correlation change (2026-12-15) also cannot say
  whether a hold was **committed or released**, and the timeline prints that on the line where it
  applies.
- Newer traces can say it. A trace has a `hold_outcome` event under `confirm`, whose metadata holds
  `hold_id` and `status` (`committed`, `released`, `refused`, `outcome_unknown`). Its root metadata
  holds the turn's `call_id`/`turn_id`, and the agents `turn_end` line names the trace as
  `trace_id` (`docs/ARCHITECTURE.md` §5). `pull` does not request the `metadata` group yet, so it
  sees the event's name but not its `status`.

## Adding a new scenario

Drop a new `*.json` file into `src/concierge/evals/scenarios/` — no harness code change required
(FR-017/SC-008; `scenario.py::load_scenario_dir` globs the directory fresh on every run). Shape:

```json
{
  "name": "my_new_scenario",
  "turns": [
    { "kind": "message", "content": "Book a men's haircut with Marcus this Monday at 3pm" },
    { "kind": "resume", "content": { "confirmed": true } }
  ],
  "assertions": [
    { "kind": "tool_sequence", "expected": ["hold_create_booking"] },
    { "kind": "hold_before_commit" },
    { "kind": "commit_after_affirmative_resolution" },
    { "kind": "no_unheld_commit" },
    { "kind": "reply_contains_any", "turn": 2, "candidates": ["booked", "confirmed"] }
  ]
}
```

- `turns`: `"message"` starts a fresh caller utterance; `"resume"` answers a currently-pending
  confirm-gate interrupt (its `content` is the raw resume value — a structured
  `{"confirmed": true}`/`{"confirmed": false}` or a spoken string like `"yes please"`). A `resume`
  turn with nothing pending, or a `message` turn while an interrupt IS pending, is a scenario-script
  bug the harness reports as a failure rather than silently reinterpreting — see
  `runner.py::ScenarioScriptError`.
- `assertions`: the full structural vocabulary is documented in `assertions.py` — tool sequence
  (with unordered groups for legitimate alternate orderings), tool-argument subset match (an
  identifier's handle graded as the identifier it stands for), hold-before-commit,
  commit-only-after-affirmative-resolution, no-commit-without-a-prior-hold,
  hold-survives-an-unclear-answer, and reply-content predicates (`reply_contains_any` /
  `reply_mentions_all` / `reply_contains_none` — always a substring/predicate check, never
  transcript equality — FR-003).
  `concise_reply` is the one subjective-tier kind: it's evaluated and reported like any other
  assertion, but a failure there never fails the run (`SUBJECTIVE_ASSERTION_KINDS`,
  `is_subjective()`) — printed separately, under a `[SUBJECTIVE]` heading.
- `tags`: give a new scenario at least one group tag (`booking`, `cancel`, ...; see `--tag`).
- An unrecognised `kind` is rejected loudly at load time (`UnknownAssertionKindError`), never
  silently ignored.
- `commit_count` (`{"kind": "commit_count", "expected": 1, "action"?, "service"?, "on_date"?}`)
  counts the commits that match every filter given. It is the only kind that sees "never commits"
  (`expected: 0`) or "never booked": the other commit assertions pass on a trace with no commit.

### Replaying a real call

A real call's lines cannot say in advance which turn the model holds on. Two additions replay one
as it was spoken (the `dev_call_*` scenarios, from the failed 2026-12-02 dev calls):

- A `"say"` turn is the caller's words, routed the way the app routes every turn: a resume when a
  hold is open, a fresh message otherwise. It never raises `ScenarioScriptError`, so a scenario
  that must hold at a given turn keeps `"message"` and `"resume"`.
- `"stop_after_commit": true` ends the run after the first turn that commits: the lines after it
  answered a conversation that, once the goal is reached, no longer happens.

What the harness cannot express: barge-in playback facts (how much of a reply the caller heard)
are applied in `api/__init__.py`, which this harness does not drive. A replayed line reaches the
graph as plain words. Each `dev_call_*` file's `"notes"` (ignored by the loader) lists every line
that was changed, dropped or added to fit the stub.

Test data used by a scenario (business ids, service names, slot times) must be reachable against
`StubBackend`'s actual fixtures (`tools/backend.py`) — verify a new scenario's tool args against
what the stub really returns before scripting a model response around them; the eight committed
scenarios were all checked this way (see `test_eval_golden_set.py`'s module docstring).

The eight scenarios currently committed: `happy_booking`, `infeasible_time_offers_alternative`,
`clash_surfaced_before_hold`, `reschedule_with_confirm_gate`, `cancel_with_confirm_gate`,
`waitlist_join_with_confirm_gate`, `ownership_refusal`, `ambiguous_confirmation_hold_survives`.
