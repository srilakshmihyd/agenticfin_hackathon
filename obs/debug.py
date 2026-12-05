"""Operator's view of one run: what broke, where payments stop, where the time goes.

    python -m obs.debug runs/town-20261205-174803.obs.jsonl    # exit 1 if anything is at level "error"

Pure functions of the event list, like metrics.py. The dashboard's debug view
and the command above only format what these return.

Definitions:
- A PROBLEM is something the log itself says went wrong. Nothing is inferred
  from a number looking odd. The sources are: a failing invariant check, a
  malformed or lost log line, an exception recorded on a span, an upstream
  event whose decision or reason code is a failure word (the sets below, taken
  from agentcircuit.shared.observability), a model reply that failed
  validation, a wall clock that stepped back (see from_teamlog.py), and what
  the simulator's own summary says about its run.
  "error" means work was lost or a component failed. "warn" means the pipeline
  took a fallback path (a retry, a skipped step, an incomplete analysis).
- IN FLIGHT is every payment or dispute that has not reached its next stage,
  with how long it has waited and which component owes the next event.
- "Now" is the latest timestamp in the log, never the wall clock, so a
  recorded run reports the same waits as it did live. Whether the log is still
  growing is the one question that needs the wall clock, and the page asks it.
- FLOW is a list of (from stage, to stage, count) links. Every sent payment
  is on exactly one path, so a count that leaks to "not received" or
  "undecided" is the stage where payments are being lost.
- A SILENCE is a stretch in which no event was logged and no span was open.
  Time the pipeline spends where nobody logs (the simulator's agents waiting
  on their model, for one) shows up here and nowhere else.
- Times are nanoseconds since the first event; durations are nanoseconds.
"""

from __future__ import annotations

from collections import Counter

from obs import metrics
from obs.events import Event
from obs.invariants import Check
from obs.provenance import key

FAILED = {"FAILED", "LEASE_LOST"}  # upstream decisions
ERROR_CODES = {"NODE_ERROR", "TOOL_ERROR"}  # upstream reason codes
WARN_CODES = {"BUDGET_EXHAUSTED", "ANALYSIS_INCOMPLETE", "LEASE_EXPIRED", "EVIDENCE_LEDGER_MISMATCH"}
WORD = {"approve": "approved", "reject": "rejected", "hold": "held"}


def _real(events: list[Event]) -> list[Event]:
    """Events with a usable timestamp: a line that did not parse has none."""
    return [e for e in events if e.pid >= 0]


def _t0(events: list[Event]) -> int:
    return min((e.t_start_ns for e in _real(events)), default=0)


def _now(events: list[Event]) -> int:
    return max((e.t_end_ns for e in _real(events)), default=0)


def label(e: Event) -> str:
    """What an event is, in the words of whoever logged it."""
    what = e.attrs.get("event_type") or e.kind
    detail = e.rule if e.rule and e.rule != what else None
    return f"{what} ({detail})" if detail else what


def _row(e: Event, level: str, what: str, detail: object, t0: int) -> dict:
    return {"level": level, "at_ns": e.t_end_ns - t0 if e.pid >= 0 else None, "component": e.component,
            "what": what, "detail": str(detail or "")[:300], "key": key(e) if e.trace_id != "?" else None}


def _event_problem(e: Event, t0: int) -> dict | None:
    data = e.attrs.get("data") or {}
    codes = {e.attrs.get("reason_code"), *(data.get("reason_codes") or [])} - {None}
    said = data.get("error") or data.get("errors") or data.get("stop_reason") or e.reason
    if e.kind == "obs_error":
        return _row(e, "error", "malformed or lost log event", e.reason, t0)
    if e.attrs.get("error"):
        return _row(e, "error", f"exception in {label(e)}", e.attrs["error"], t0)
    if e.decision in FAILED or codes & ERROR_CODES or data.get("error"):
        return _row(e, "error", f"{label(e)}: {e.decision or 'error'}", said or ", ".join(sorted(codes)), t0)
    if e.kind == "step" and e.rule == "clock_step":
        return _row(e, "warn", "upstream wall clock stepped back", e.reason, t0)
    if e.kind == "validation" and e.decision == "invalid":
        return _row(e, "warn", f"model reply failed validation, attempt {e.attempt or 1}", e.reason, t0)
    if e.decision == "INVESTIGATION_INCOMPLETE" or codes & WARN_CODES:
        return _row(e, "warn", f"{label(e)}: {', '.join(sorted(codes & WARN_CODES)) or e.decision}", said, t0)
    return None


def _run_problems(events: list[Event], t0: int) -> list[dict]:
    """What the simulator's own summary (run_end attrs, see from_teamlog.py) says about the run."""
    end = next((e for e in events if e.kind == "run_end"), None)
    if end is None or not any("event_type" in e.attrs for e in events):
        return []  # still running, or not a log exported from the shared log
    if not any(e.attrs.get("event_type") == "run.summary" and e.component == "simulator" for e in events):
        return [_row(end, "error", "run closed without the simulator's summary",
                     "the simulator was killed or crashed before it finished: read the process output", t0)]
    sim = end.attrs.get("simulator") or {}  # absent in a log exported before this was recorded
    llm, out = sim.get("llm") or {}, []
    if str(sim.get("stop_reason") or "").startswith("error"):
        out.append(_row(end, "error", "the simulator stopped on an error", sim["stop_reason"], t0))
    for n, what in ((llm.get("errors"), "simulator model calls failed"),
                    (llm.get("invalid_json"), "simulator model replies were not valid JSON")):
        if n:
            out.append(_row(end, "warn", what, f"{n} of {llm.get('calls')} calls", t0))
    if sim.get("failed_actions"):
        out.append(_row(end, "warn", "simulator actions were refused",
                        f"{sim['failed_actions']} of {sim.get('actions')} actions", t0))
    return out


def problems(events: list[Event], checks: list[Check] = ()) -> list[dict]:
    """Failing checks, then run-level problems, then problem events newest first."""
    t0 = _t0(events)
    out = [{"level": "error", "at_ns": None, "component": "obs", "what": f"check failed: {c.name}",
            "detail": c.detail, "key": next(iter(c.offenders), None)} for c in checks if c.ok is False]
    found = [p for p in (_event_problem(e, t0) for e in events) if p]
    return out + _run_problems(events, t0) + sorted(found, key=lambda p: -(p["at_ns"] or 0))


def in_flight(events: list[Event]) -> list[dict]:
    """Payments and disputes waiting for their next stage, longest wait first."""
    t0, now = _t0(events), _now(events)
    sent = {e.tx_id: e for e in events if e.kind == "tx_sent"}
    got = {e.tx_id: e for e in events if e.kind == "tx_received"}
    first, last = metrics.first_decisions(events), metrics.outcomes(events)
    filed = {e.dispute_id: e for e in events if e.kind == "dispute_filed"}
    ruled = {e.dispute_id for e in events if e.kind == "dispute_decision"}
    rows = []
    for tx, e in sent.items():
        if tx not in first:
            since = got.get(tx, e)
            rows.append((tx, key(e), "received, not decided" if tx in got else "sent, not received", "risk", since))
        elif last[tx] == "hold":
            rows.append((tx, key(e), "held, not resolved", "investigator", first[tx]))
    rows += [(d, key(e), "dispute filed, not decided", "dispute", e) for d, e in filed.items() if d not in ruled]
    return sorted(({"id": i, "key": k, "stage": stage, "waiting_on": who, "since_ns": e.t_end_ns - t0,
                    "waiting_ns": now - e.t_end_ns} for i, k, stage, who, e in rows),
                  key=lambda r: -r["waiting_ns"])


def flow(events: list[Event]) -> list[dict]:
    """Stage-to-stage counts for payments, frozen agents and disputes. Empty links are omitted."""
    sent = {e.tx_id for e in events if e.kind == "tx_sent"}
    got = {e.tx_id for e in events if e.kind == "tx_received"}
    first, last = metrics.first_decisions(events), metrics.outcomes(events)
    links: Counter = Counter()
    for tx in sent:
        stage = "received" if tx in got else "not received"
        links["sent", stage] += 1
        if tx not in first:
            links[stage, "undecided"] += stage == "received"
            continue
        links[stage, WORD[first[tx].decision]] += 1
        if first[tx].decision == "hold":
            links["held", "rejected after review" if last[tx] == "reject" else "still held"] += 1
    state: dict[str, bool] = {}
    for e in sorted((e for e in events if e.kind in ("freeze", "unfreeze")), key=lambda e: (e.t_start_ns, e.seq)):
        state.update((a, e.kind == "freeze") for a in e.agents if e.kind == "freeze" or a in state)
    for is_frozen in state.values():
        links["frozen", "still frozen" if is_frozen else "unfrozen"] += 1
    ruling = {e.dispute_id or e.span_id: e.decision for e in events if e.kind == "dispute_decision"}
    for d in {e.dispute_id for e in events if e.kind == "dispute_filed"} | set(ruling):
        word = ruling.get(d)
        links["disputes", "upheld" if word in metrics.UPHELD else "denied" if word in metrics.DENIED
              else "human review" if word else "dispute undecided"] += 1
    return [{"from": a, "to": b, "n": n} for (a, b), n in links.items() if n]


def stages(events: list[Event]) -> dict[str, dict[str, int]]:
    """How long each hand-off takes, per payment or dispute: n, p50, p95, max."""
    sent = {e.tx_id: e for e in events if e.kind == "tx_sent"}
    got = {e.tx_id: e for e in events if e.kind == "tx_received"}
    first = metrics.first_decisions(events)
    final = {e.tx_id: e for e in events if e.kind == "tx_decision"}
    filed = {e.dispute_id: e for e in events if e.kind == "dispute_filed"}
    samples = {
        "sent to received": [got[t].t_start_ns - sent[t].t_start_ns for t in got if t in sent],
        "received to first decision": [first[t].t_end_ns - got[t].t_start_ns for t in first if t in got],
        "hold to resolution": [final[t].t_end_ns - d.t_end_ns for t, d in first.items()
                               if d.decision == "hold" and final[t] is not d],
        "dispute filed to decided": [e.t_end_ns - filed[e.dispute_id].t_start_ns for e in events
                                     if e.kind == "dispute_decision" and e.dispute_id in filed],
    }
    return {name: {"n": len(xs), "p50": metrics.percentile(sorted(xs), 50), "p95": metrics.percentile(sorted(xs), 95),
                   "max": max(xs)} for name, xs in samples.items() if xs}


def slowest(events: list[Event], n: int = 10) -> list[dict]:
    """The longest spans, whole duration (not self time): the single slow calls a percentile hides."""
    t0 = _t0(events)
    spans = sorted((e for e in _real(events) if e.t_end_ns > e.t_start_ns), key=lambda e: e.t_start_ns - e.t_end_ns)
    return [{"ns": e.t_end_ns - e.t_start_ns, "at_ns": e.t_start_ns - t0, "component": e.component,
             "what": label(e), "id": e.dispute_id or e.tx_id, "key": key(e)} for e in spans[:n]]


def silences(events: list[Event], n: int = 10) -> list[dict]:
    """The longest stretches with no event and no open span, and the events on either side."""
    t0, out = _t0(events), []
    ordered = sorted(_real(events), key=lambda e: (e.t_start_ns, e.seq))
    last = ordered[0] if ordered else None
    for e in ordered[1:]:
        if e.t_start_ns > last.t_end_ns:
            out.append({"ns": e.t_start_ns - last.t_end_ns, "at_ns": last.t_end_ns - t0,
                        "after": f"{last.component}: {label(last)}", "before": f"{e.component}: {label(e)}",
                        "key": key(e)})
        if e.t_end_ns >= last.t_end_ns:
            last = e
    return sorted(out, key=lambda g: -g["ns"])[:n]


def activity(events: list[Event]) -> list[dict]:
    """When each event was logged, for a chart of the run over time."""
    t0 = _t0(events)
    return [{"at_ns": e.t_end_ns - t0, "component": e.component} for e in _real(events)]


def report(events: list[Event], checks: list[Check] = ()) -> dict:
    """Everything above in one dict: what the debug view and the command line print."""
    return {"problems": problems(events, checks), "in_flight": in_flight(events), "flow": flow(events),
            "stages": stages(events), "slowest": slowest(events), "silences": silences(events),
            "span_ns": _now(events) - _t0(events)}


if __name__ == "__main__":
    import sys

    from obs import invariants
    from obs.events import read_events

    log = read_events(sys.argv[1])
    r = report(log, invariants.check_all(log))

    def ms(ns: int | None) -> str:
        return "       -" if ns is None else f"{ns / 1e6:8.1f}"

    done = any(e.kind == "run_end" for e in log)
    print(f"{sys.argv[1]}: {len(log)} events over {r['span_ns'] / 1e9:.1f} s, {'complete' if done else 'NOT ended'}")
    print(f"\nPROBLEMS ({len(r['problems'])})")
    for p in r["problems"]:
        print(f"  {p['level']:5} {ms(p['at_ns'])} ms  {p['component']:12} {p['what']}: {p['detail']}  [{p['key']}]")
    print(f"\nIN FLIGHT ({len(r['in_flight'])})")
    for w in r["in_flight"][:20]:
        print(f"  {w['id']:28} {w['stage']:28} waiting {ms(w['waiting_ns'])} ms on {w['waiting_on']}")
    print("\nFLOW")
    for link in r["flow"]:
        print(f"  {link['from']:>14} -> {link['to']:22} {link['n']}")
    print("\nSTAGE LATENCY (ms)        n      p50      p95      max")
    for name, s in r["stages"].items():
        print(f"  {name:22} {s['n']:3} {ms(s['p50'])} {ms(s['p95'])} {ms(s['max'])}")
    print("\nSLOWEST SPANS (ms)")
    for s in r["slowest"]:
        print(f"  {ms(s['ns'])}  {s['component']:12} {s['what']}  [{s['key']}]")
    print("\nLONGEST SILENCES (ms)")
    for g in r["silences"]:
        print(f"  {ms(g['ns'])}  after {g['after']}  ->  before {g['before']}")
    sys.exit(any(p["level"] == "error" for p in r["problems"]))
