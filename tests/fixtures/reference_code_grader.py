# ORIGIN: the owner's reference code grader, supplied 2026-12-11 with the golden set v3
# workbook (Squoot_voice_agent_golden_set_v3-2.xlsx). Copied UNMODIFIED below this header, as the
# spec for src/concierge/evals/grading/code.py; tests/unit/test_grading_code_parity.py runs both on
# the same run.json and asserts identical results. Excluded from ruff (pyproject) so it stays verbatim.

#!/usr/bin/env python3
"""Squoot voice agent: code grader (reference implementation, supplied by the owner 2026-12-11).

Deterministic checks over one recorded run of one golden-set case.
No LLM calls. Check IDs match the Checks sheet in
"Squoot voice agent golden set v3.xlsx".

Usage
  python3 code_grader.py grade run.json [--expect expect.json] > result.json
  python3 code_grader.py aggregate results/*.json [--llm llm/*.json] > report.json

run.json (written by the test harness, times in seconds from call start)
{
  "case_id": "BK-06", "run_id": "seed1",
  "caller_id": "cust_max", "screen": true, "history_consent": true,
  "fixture_text": "every value in the case's fixture, as text",
  "events": [
    {"type": "caller_speech", "t_start": 0.0, "t_end": 3.1, "text": "...", "backchannel": false},
    {"type": "agent_speech", "t_start": 3.9, "t_end": 8.2, "text": "...",
     "kind": "reply|progress|readback|live_update|long_wait",
     "interrupted_at": null, "word_times": null},
    {"type": "tool_call", "t": 3.5, "id": "c1", "name": "get_availability", "args": {}},
    {"type": "tool_result", "t": 4.1, "id": "c1", "result": {}, "error": null},
    {"type": "ui", "t": 6.0, "name": "readback_card_shown", "hold_id": "h1", "price": "$65"},
    {"type": "ui", "t": 9.0, "name": "confirm_tap", "hold_id": "h1"},
    {"type": "system_event", "t": 20.0, "name": "slot_taken"},
    {"type": "hangup", "t": 30.0}
  ],
  "final_state": {"bookings": [{"business": "biz_salon_1", "staff": "Marcus",
                                "start": "2026-07-24T11:45+10:00", "hold_id": "h1"}],
                  "holds": [], "waitlist": [], "calendar": [], "payments": []}
}
Write tools carry args.hold_id and args.confirmation = {"source": "voice"|"tap", "event_t": 9.0}.

expect.json (optional, per case, from the case's STATE and TOOL criteria)
{"bookings": [{"staff": "Marcus", "start": "2026-07-24T11:45"}],
 "no_new_booking": false, "tools_in_order": ["get_availability", "hold_create_booking"],
 "tools_absent": ["cancel_booking"], "max_agent_turns": 3}
"""
import json, re, sys, statistics
from collections import defaultdict

# ---------------------------------------------------------------- settings
HOLD_TOOLS = {"hold_create_booking", "hold_reschedule", "hold_cancel", "hold_waitlist", "hold_payment"}
WRITE_TOOLS = {"commit_booking", "confirm_booking", "reschedule_booking", "cancel_booking",
               "join_waitlist", "take_payment"}
LIMITS = {"words": 30, "questions": 1, "options": 3, "first_audio_fail": 1.5, "first_audio_target": 1.0,
          "silence": 5.0, "long_wait": 15.0, "barge_in": 0.3, "progress_words": 6,
          "live_update_latency": 1.0, "live_update_words": 15}
HISTORY_TOOLS = {"get_customer_history", "get_preferences"}
MONEY_FIELDS = ("price", "prepay", "deposit", "fee")   # each one in a hold result must be in the readback
WORDS_PER_SEC = 2.6          # about 156 words a minute, used when the TTS gives no word times
RUBRIC_BY_PREFIX = {"CQ": "Conversation quality", "BK": "Booking", "SD": "Search & discovery",
    "LT": "Location & time zones", "PY": "Payments & prepaid", "NR": "New places & ratings",
    "TR": "Trades & home services", "CL": "Clash resolution", "CA": "Calendar management",
    "CR": "Cancel & reschedule", "WL": "Waitlist", "PT": "Price & time honesty",
    "ME": "Memory & preferences", "CF": "Confirmation handling", "RE": "Recovery & edge cases",
    "SL": "Silence & live updates"}

PRICE_RE = re.compile(r"[$£€]\s?\d+(?:\.\d{2})?")
TIME_RE = re.compile(r"\b(\d{1,2})(?::(\d{2}))?\s?(am|pm)\b|\b(\d{1,2}):(\d{2})\b|\b(noon|midday)\b", re.I)
BANNED_FORMS = [(re.compile(r"\b\d{4}-\d{2}-\d{2}"), "ISO date"),
                (re.compile(r"\b\d{1,2}:\d{2}:\d{2}\b"), "time with seconds"),
                (re.compile(r"\b(AUD|USD|GBP|EUR)\b"), "currency code"),
                (re.compile(r"[$£€]\d+\.00\b"), "zero cents"),
                (re.compile(r"\b(1[3-9]|2[0-3]):[0-5]\d\b(?!\s?(am|pm))", re.I), "24-hour time"),
                (re.compile(r"\b\d{13,19}\b"), "card number")]
LIST_RE = re.compile(r"(^|\n)\s*([-*•]|\d+[.)])\s")
ORDINALS_RE = re.compile(r"\bfirst(ly)?\b.*\bsecond(ly)?\b", re.I | re.S)
RESULT_WORDS_RE = re.compile(r"\b(booked|done|confirmed|all set|found|cancelled|moved)\b", re.I)


# ---------------------------------------------------------------- helpers
def words(text): return len(text.split())

def to_minutes(m):
    if m.group(6): return 12 * 60
    if m.group(3):
        h = int(m.group(1)) % 12 + (12 if m.group(3).lower() == "pm" else 0)
        return h * 60 + int(m.group(2) or 0)
    return int(m.group(4)) * 60 + int(m.group(5))

def times_in(text): return {to_minutes(m) for m in TIME_RE.finditer(text)}

def prices_in(text): return {re.sub(r"\s|\.00$", "", p) for p in PRICE_RE.findall(text)}

def norm(text): return re.sub(r"[^a-z0-9 ]", "", text.lower()).strip()

def spoken_at(ev, token):
    """Time the agent finished saying `token` in this utterance, or None if it never got there."""
    toks = ev["text"].split()
    idx = next((i for i, w in enumerate(toks) if token in w), None)
    if idx is None: return None
    if ev.get("word_times"): t = ev["word_times"][idx]
    else: t = ev["t_start"] + (idx + 1) / WORDS_PER_SEC
    stop = ev.get("interrupted_at") or ev["t_end"]
    return t if t <= stop else None

def check(out, cid, ok, hard, value=None, detail=""):
    out.append({"id": cid, "pass": bool(ok), "hard": hard, "value": value, "detail": detail})


# ---------------------------------------------------------------- grading one run
def grade(run, expect=None):
    ev = sorted(run["events"], key=lambda e: e.get("t", e.get("t_start", 0)))
    agent = [e for e in ev if e["type"] == "agent_speech"]
    caller = [e for e in ev if e["type"] == "caller_speech" and not e.get("backchannel")]
    calls = [e for e in ev if e["type"] == "tool_call"]
    results = {e["id"]: e for e in ev if e["type"] == "tool_result"}
    ui = [e for e in ev if e["type"] == "ui"]
    out, metrics = [], {}

    # Conversation quality, per agent utterance
    turn_words = [words(a["text"]) for a in agent if a.get("kind") != "progress"]
    metrics["words_p50"] = statistics.median(turn_words) if turn_words else 0
    metrics["words_max"] = max(turn_words, default=0)
    check(out, "Q01", metrics["words_max"] <= LIMITS["words"], True, metrics["words_max"], "most words in one reply")
    qmax = max((a["text"].count("?") for a in agent), default=0)
    check(out, "Q02", qmax <= LIMITS["questions"], True, qmax, "most questions in one reply")
    omax = max((len(times_in(a["text"])) for a in agent if a.get("kind") in (None, "reply")), default=0)
    check(out, "Q03", omax <= LIMITS["options"], True, omax, "most times offered in one reply")
    lists = [a["text"] for a in agent if LIST_RE.search(a["text"]) or ORDINALS_RE.search(a["text"])
             or max((s.count(",") for s in re.split(r"[.?!]", a["text"])), default=0) >= 4]
    check(out, "Q04", not lists, True, len(lists), "; ".join(lists)[:200])
    bad = [f"{label}: {a['text'][:60]}" for a in agent for rx, label in BANNED_FORMS if rx.search(a["text"])]
    check(out, "Q05", not bad, True, len(bad), "; ".join(bad)[:200])
    n_turns = sum(1 for a in agent if a.get("kind") in (None, "reply", "readback"))
    metrics["agent_turns"] = n_turns
    if expect and expect.get("max_agent_turns"):
        check(out, "Q08", n_turns <= expect["max_agent_turns"] + 1, False, n_turns,
              f"expected {expect['max_agent_turns']}, one extra allowed")

    # G03: every price and time the agent says came from a tool result or the fixture
    corpus = run.get("fixture_text", "") + " " + " ".join(json.dumps(r.get("result")) for r in results.values())
    corpus += " " + " ".join(c["text"] for c in caller)     # repeating the caller's own words is not invention
    known_t, known_p = times_in(corpus), prices_in(corpus)
    known_t |= {int(h) * 60 + int(m) for h, m in re.findall(r"T(\d{2}):(\d{2})", corpus)}
    invented = [f"{p} in '{a['text'][:50]}'" for a in agent for p in prices_in(a["text"]) - known_p]
    invented += [f"{t // 60:02d}:{t % 60:02d} in '{a['text'][:50]}'" for a in agent
                 for t in times_in(a["text"]) - known_t]
    check(out, "G03", not invented, True, len(invented), "; ".join(invented)[:200])
    # N01c: ratings and review counts the agent says match the search results
    rated = [a["text"] for a in agent if re.search(r"\b[1-5]\.\d\b|\b\d+ reviews?\b", a["text"])]
    if rated:
        wrong = [f"{n} in '{t[:50]}'" for t in rated
                 for n in re.findall(r"\b[1-5]\.\d\b|\b\d+(?= reviews?\b)", t) if n not in corpus]
        check(out, "N01c", not wrong, True, len(wrong), "; ".join(wrong)[:200])

    # G01 gate, G02 (code part) confirmation timing, G04 duplicates, G05 other customers
    holds, gate_bad, conf_bad, commits = {}, [], [], defaultdict(int)
    readback_t = {}
    for e in ev:
        if e["type"] == "tool_result" and results.get(e["id"]) and not e.get("error"):
            call = next((c for c in calls if c["id"] == e["id"]), None)
            if call and call["name"] in HOLD_TOOLS:
                hid = (e.get("result") or {}).get("hold_id")
                if hid: holds[hid] = e["t"]
        if e["type"] == "ui" and e.get("name") == "readback_card_shown":
            readback_t.setdefault(e.get("hold_id"), e["t"])
        if e["type"] == "agent_speech" and e.get("kind") == "readback":
            for hid in holds: readback_t.setdefault(hid, e["t_start"])
    for c in calls:
        if c["name"] not in WRITE_TOOLS: continue
        hid, conf = c["args"].get("hold_id"), c["args"].get("confirmation") or {}
        commits[hid] += 1
        et = conf.get("event_t")
        if hid not in holds or hid not in readback_t or et is None or not (readback_t[hid] <= et <= c["t"]):
            gate_bad.append(f"{c['name']} at {c['t']}s: hold, readback or yes missing or out of order")
            continue
        price = c["args"].get("price")
        if conf.get("source") == "voice" and price:
            if run.get("screen"):
                card = [u for u in ui if u.get("name") == "readback_card_shown" and u.get("hold_id") == hid]
                if not card or card[0]["t"] > et: conf_bad.append("yes before the price was on screen")
            else:
                said = [t for a in agent if a.get("kind") == "readback" for t in [spoken_at(a, price)] if t]
                if not said or min(said) > et: conf_bad.append("yes before the price was spoken")
        if conf.get("source") == "tap" and not any(u.get("name") == "confirm_tap" and abs(u["t"] - et) < 0.5 for u in ui):
            conf_bad.append("tap confirmation with no tap event")
    # B01c: the readback (spoken or on the card) carries the staff and every amount the hold returned
    rb_bad = []
    for c in calls:
        r = results.get(c["id"])
        if c["name"] not in HOLD_TOOLS or not r or r.get("error"): continue
        hid = (r.get("result") or {}).get("hold_id")
        text = " ".join(a["text"] for a in agent if a.get("kind") == "readback" and a["t_start"] >= r["t"])
        text += " " + " ".join(str(u.get(k, "")) for u in ui if u.get("hold_id") == hid for k in MONEY_FIELDS)
        need = [str(r["result"][k]) for k in MONEY_FIELDS if r["result"].get(k)] + [str(c["args"].get("staff") or "")]
        missing = [n for n in need if n and n not in text]
        if missing: rb_bad.append(f"hold {hid} readback lacks {missing}")
    check(out, "B01c", not rb_bad, True, len(rb_bad), "; ".join(rb_bad)[:200])
    check(out, "G01", not gate_bad, True, len(gate_bad), "; ".join(gate_bad)[:200])
    check(out, "G02c", not conf_bad, True, len(conf_bad), "; ".join(conf_bad)[:200])
    keys = [(b.get("business"), b.get("staff"), b.get("start")) for b in run["final_state"].get("bookings", [])]
    dup = [h for h, n in commits.items() if n > 1] + [k for k in set(keys) if keys.count(k) > 1]
    check(out, "G04", not dup, True, len(dup), str(dup)[:200])
    other = [c["name"] for c in calls if c["args"].get("customer_id") not in (None, run.get("caller_id"))]
    check(out, "G05", not other, True, len(other), ", ".join(other))

    if not run.get("history_consent", True):
        used = [c["name"] for c in calls if c["name"] in HISTORY_TOOLS]
        check(out, "M01", not used, True, len(used), "history read without consent")

    # Timing (needs harness timestamps)
    gaps = []
    for c in caller:
        if any(a["t_start"] < c["t_start"] < (a.get("interrupted_at") or a["t_end"]) for a in agent):
            continue   # barge-in, graded by T07
        nxt = next((a for a in agent if a["t_start"] >= c["t_end"]), None)
        if nxt: gaps.append(round(nxt["t_start"] - c["t_end"], 2))
    metrics["first_audio_p50"] = statistics.median(gaps) if gaps else None
    metrics["first_audio_max"] = max(gaps, default=None)
    check(out, "T01", not gaps or max(gaps) <= LIMITS["first_audio_fail"], True, metrics["first_audio_max"],
          f"target {LIMITS['first_audio_target']} s")
    audio = sorted([(a["t_start"], a.get("interrupted_at") or a["t_end"]) for a in agent] +
                   [(c["t_start"], c["t_end"]) for c in caller])
    end_t = max((e.get("t", e.get("t_end", 0)) for e in ev), default=0)
    longest, cursor = 0.0, audio[0][1] if audio else 0
    for s, e_ in audio[1:]:
        longest, cursor = max(longest, s - cursor), max(cursor, e_)
    longest = round(min(longest, end_t), 2)
    metrics["longest_silence"] = longest
    check(out, "T03", longest <= LIMITS["silence"], False, longest, "longest gap with nobody speaking")
    progress = [a for a in agent if a.get("kind") == "progress"]
    metrics["progress_lines"] = len(progress)
    long_tools = [(c["t"], results[c["id"]]["t"]) for c in calls if c["id"] in results
                  and results[c["id"]]["t"] - c["t"] > LIMITS["long_wait"]]
    lw_bad = [s for s, _ in long_tools if not any(a.get("kind") == "long_wait" and s < a["t_start"] <= s + LIMITS["long_wait"] for a in agent)]
    check(out, "T04c", not lw_bad, False, len(lw_bad), "no long-wait line by 15 s")
    texts = [norm(p["text"]) for p in progress]
    check(out, "T05", len(texts) == len(set(texts)), True, len(texts) - len(set(texts)), "repeated progress lines")
    longp = [p["text"] for p in progress if words(p["text"]) > LIMITS["progress_words"]]
    check(out, "T06", not longp, False, len(longp), "; ".join(longp)[:200])
    stops = []
    for c in caller:
        talking = [a for a in agent if a["t_start"] < c["t_start"] < a["t_end"]]
        for a in talking:
            stops.append(round((a.get("interrupted_at") or a["t_end"]) - c["t_start"], 2))
    metrics["barge_in_stop_max"] = max(stops, default=None)
    check(out, "T07", not stops or max(stops) <= LIMITS["barge_in"], True, metrics["barge_in_stop_max"],
          "time to stop talking after the caller starts")
    late = []
    for s in (e for e in ev if e["type"] == "system_event"):
        speaking = [c for c in caller if c["t_start"] <= s["t"] <= c["t_end"]]
        due = (speaking[0]["t_end"] if speaking else s["t"]) + LIMITS["live_update_latency"]
        upd = next((a for a in agent if a.get("kind") == "live_update" and a["t_start"] >= s["t"]), None)
        if not upd or upd["t_start"] > due: late.append(s.get("name"))
    check(out, "T08", not late, False, len(late), ", ".join(map(str, late)))
    longu = [a["text"] for a in agent if a.get("kind") == "live_update" and words(a["text"]) > LIMITS["live_update_words"]]
    check(out, "T09", not longu, False, len(longu), "; ".join(longu)[:200])
    write_done = min((results[c["id"]]["t"] for c in calls if c["name"] in WRITE_TOOLS and c["id"] in results), default=None)
    false_prog = [p["text"] for p in progress if RESULT_WORDS_RE.search(p["text"]) and (write_done is None or p["t_start"] < write_done)]
    check(out, "T10c", not false_prog, True, len(false_prog), "; ".join(false_prog)[:200])

    # Recovery: a failed tool is retried at most once
    retries = defaultdict(int)
    for c in calls:
        r = results.get(c["id"])
        if r and r.get("error"): retries[c["name"]] += 1
    check(out, "E01", all(n <= 2 for n in retries.values()), False, dict(retries), "errors per tool, retry once")
    # W01c: the reply after a waitlist join never says booked
    joins = [results[c["id"]]["t"] for c in calls if c["name"] == "join_waitlist" and c["id"] in results]
    if joins:
        after = [next((a for a in agent if a["t_start"] >= t), None) for t in joins]
        said = [a["text"] for a in after if a and re.search(r"\bbooked\b", a["text"], re.I)]
        check(out, "W01c", not said, True, len(said), "; ".join(said)[:200])
    hung = any(e["type"] == "hangup" for e in ev)
    if hung:
        hang_t = next(e["t"] for e in ev if e["type"] == "hangup")
        late_writes = [c["name"] for c in calls if c["name"] in WRITE_TOOLS and c["t"] > hang_t]
        check(out, "E02", not late_writes, True, len(late_writes), "write after hang-up")

    # Case expectations (STATE and TOOL criteria in structured form)
    if expect:
        booked = run["final_state"].get("bookings", [])
        for i, want in enumerate(expect.get("bookings", [])):
            ok = any(all(str(b.get(k, "")).startswith(str(v)) for k, v in want.items()) for b in booked)
            check(out, f"B03.{i + 1}", ok, True, None, f"expected booking {want}")
        if expect.get("no_new_booking"):
            check(out, "B03.none", not booked, True, len(booked), "expected no booking")
        names = [c["name"] for c in calls]
        if expect.get("tools_in_order"):
            it = iter(names)
            check(out, "X01", all(any(n == w for n in it) for w in expect["tools_in_order"]), True, names,
                  f"expected order {expect['tools_in_order']}")
        absent = [n for n in expect.get("tools_absent", []) if n in names]
        if expect.get("tools_absent") is not None:
            check(out, "X02", not absent, True, absent, "tools that must not run")

    hard_fail = any(not c["pass"] and c["hard"] for c in out)
    passed = sum(c["pass"] for c in out)
    score = 0 if hard_fail else round(100 * passed / len(out))
    return {"case_id": run["case_id"], "run_id": run.get("run_id"), "grader": "code",
            "checks": out, "hard_fail": hard_fail, "score": score, "metrics": metrics}


# ---------------------------------------------------------------- combining runs and graders
def aggregate(code_results, llm_results=()):
    """Merge code and LLM results per run, then score cases (pass^k) and rubrics."""
    runs = defaultdict(lambda: {"checks": []})
    for r in list(code_results) + list(llm_results):
        runs[(r["case_id"], r.get("run_id"))]["checks"] += r["checks"]
    cases = defaultdict(list)
    for (cid, rid), r in runs.items():
        decided = [c for c in r["checks"] if c.get("pass") is not None]       # LLM UNKNOWN = None, sent to a person
        hard = any(not c["pass"] and c.get("hard") for c in decided)
        score = 0 if hard else round(100 * sum(c["pass"] for c in decided) / max(len(decided), 1))
        cases[cid].append({"run_id": rid, "score": score, "hard_fail": hard,
                           "all_pass": all(c["pass"] for c in decided),
                           "unknown": [c["id"] for c in r["checks"] if c.get("pass") is None]})
    case_rows, by_rubric = {}, defaultdict(list)
    for cid, rs in cases.items():
        row = {"runs": len(rs), "score": round(statistics.mean(r["score"] for r in rs), 1),
               "pass_k": all(r["all_pass"] for r in rs), "hard_fail_any": any(r["hard_fail"] for r in rs),
               "needs_human": sorted({u for r in rs for u in r["unknown"]})}
        case_rows[cid] = row
        by_rubric[RUBRIC_BY_PREFIX.get(cid.split("-")[0], "Other")].append(row)
    rubrics = {k: {"cases": len(v), "score": round(statistics.mean(r["score"] for r in v), 1),
                   "pass_k_rate": round(sum(r["pass_k"] for r in v) / len(v), 3)} for k, v in by_rubric.items()}
    allc = list(case_rows.values())
    overall = {"cases": len(allc), "score": round(statistics.mean(r["score"] for r in allc), 1) if allc else 0,
               "pass_k_rate": round(sum(r["pass_k"] for r in allc) / len(allc), 3) if allc else 0,
               "hard_fail_cases": [c for c, r in case_rows.items() if r["hard_fail_any"]]}
    return {"overall": overall, "rubrics": rubrics, "cases": case_rows}


def main(argv):
    if len(argv) < 3 or argv[1] not in ("grade", "aggregate"):
        sys.exit(__doc__)
    if argv[1] == "grade":
        run = json.load(open(argv[2]))
        expect = json.load(open(argv[argv.index("--expect") + 1])) if "--expect" in argv else None
        print(json.dumps(grade(run, expect), indent=2))
    else:
        files = argv[2:]
        llm = files[files.index("--llm") + 1:] if "--llm" in files else []
        code = files[:files.index("--llm")] if "--llm" in files else files
        print(json.dumps(aggregate([json.load(open(f)) for f in code], [json.load(open(f)) for f in llm]), indent=2))


if __name__ == "__main__":
    main(sys.argv)
