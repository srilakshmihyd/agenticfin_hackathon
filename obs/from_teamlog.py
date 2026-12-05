"""Adapter: the team's shared event log -> one run log in this schema.

    python -m obs.from_teamlog runs/town-20261205-174803            # snapshot
    python -m obs.from_teamlog runs/town-20261205-174803 --follow   # until the run ends

A simulator run directory holds events.jsonl (the shared log written by
agentcircuit.shared.observability.emit) and, once the run has finished,
summary.json. This replays events.jsonl through obs.emit() into
<run dir>.obs.jsonl, which is the file the dashboard opens. Nothing in the
pipeline or the simulator changes, and nothing here imports them.

Rules this file keeps:
- emit() stays the only writer. span_id, parent and time come from upstream.
- Nothing is made up. Ground truth is the simulator's own ground_truth.label
  event: a payment's is joined on transaction_id, a dispute's becomes that
  dispute's dispute_filed event (it is written when the dispute is filed).
  The risk investigator logs no prompts or model bodies (a team decision), so
  its model calls have none to show.
- An upstream word this file does not know (a component, a decision) is
  passed through unchanged, so emit() records an obs_error and the dashboard
  goes red. Add the word to COMPONENT or DECISION; do not guess a default.
- convert() is pure, so it is tested without a run directory.

Timing. An event that carries start_ns/end_ns (a risk decision, a model call,
a tool call) becomes a span of that measured length, ending at its wall-clock
recorded_at_ns. Every other event is a moment. A model call is given the
component "llm", so its time is reported apart from the investigator's.
A risk decision from an older log with no timing spans transaction.received
to risk.decision instead.

Disputes. One upstream qwen.call is one model attempt and its validation, so
it becomes two events: an llm_call (component "qwen", with the request and
the raw response as logged) and the validation that judged it. The shared
log redacts prompts unless the caller opts out, so a request body may read
"[OMITTED]"; a call logged with no request at all says so instead of failing.

Balances. Opening and closing balances are not in the shared log. They are
read from summary.json when it exists, so "money conserved" is PENDING while
a run is in flight and judged once it has finished.
"""

from __future__ import annotations

import argparse
import json
import os
import time

import obs

COMPONENT = {"simulator": "simulator", "risk_payment": "risk", "risk_worker": "risk",
             "risk_investigator": "investigator", "dspy_risk_investigator": "investigator",
             "dispute_stub": "dispute", "dispute_agent": "dispute"}
DECISION = {"APPROVED": "approve", "REJECTED": "reject", "HELD": "hold"}
VALIDATION = {"validation_passed": "valid", "validation_failed": "invalid"}


def new_state() -> dict:
    """What convert() must remember between polls of a run that is still being written."""
    return {"seq": {}, "received_at": {}, "accounts": {}, "ended": False}


def _label(rows: list[dict], start: int, tx: str | None) -> dict | None:
    for r in rows[start:]:
        if (r["event_type"] == "ground_truth.label" and r.get("transaction_id") == tx
                and (r.get("data") or {}).get("kind") != "dispute"):
            return r["data"]
    return None


def convert(rows: list[dict], final: bool, state: dict) -> tuple[list[dict], int]:
    """Map upstream events, in file order, to emit() keyword dicts.
    Returns (fields, how many rows were used).

    Not final means the run may still be writing: stop at a transaction.sent
    whose ground-truth label has not been written yet and take it next poll.
    That is what makes a followed run come out identical to a snapshot."""
    out: list[dict] = []
    for i, r in enumerate(rows):
        what, tx, data, t = r["event_type"], r.get("transaction_id"), r.get("data") or {}, r["recorded_at_ns"]
        label = _label(rows, i + 1, tx) if what == "transaction.sent" else None
        if what == "transaction.sent" and label is None and not final:
            return out, i

        expected = state["seq"].get(r["pid"], r["seq"])
        if r["seq"] != expected:
            out.append({"component": "obs", "kind": "obs_error", "t_start_ns": t, "t_end_ns": t,
                        "reason": f"upstream pid {r['pid']} seq jumps from {expected - 1} to {r['seq']}"})
        state["seq"][r["pid"]] = r["seq"] + 1

        f = {"component": COMPONENT.get(r["component"], r["component"]), "kind": "step",
             "trace_id": r["trace_id"], "tx_id": tx, "dispute_id": r.get("dispute_id"),
             "span_id": r["span_id"], "parent_id": r.get("parent_span_id"),
             "rule": r.get("rule_id"), "reason": r.get("reason") or r.get("reason_code"),
             "attempt": r.get("attempt"), "t_start_ns": t, "t_end_ns": t,
             "attrs": {"event_type": what, "data": data}}
        timed = r.get("start_ns") is not None and r.get("end_ns") is not None
        if timed:
            f["t_start_ns"] = t - max(0, r["end_ns"] - r["start_ns"])
        if what == "investigation.node" and data.get("node") == "model":
            f["component"] = "llm"
        after: list[dict] = []  # events this row implies, written right behind it as its children
        if what == "transaction.sent":
            state["accounts"].update(zip(r.get("agent_ids") or [], (r["sender_id"], r["receiver_id"])))
            f.update(kind="tx_sent", src=r["sender_id"], dst=r["receiver_id"], amount=r["amount_cents"] / 100)
            if label:
                roles = ((r["sender_id"], label.get("sender_role")), (r["receiver_id"], label.get("receiver_role")))
                bad = [account for account, role in roles if role and role != "honest"]
                f["truth"] = bool(label["is_fraud"])
                f["ring_id"] = label.get("scheme") if f["truth"] else None  # time to detect is per fraud scheme
                f["attrs"] = {"event_type": what, "data": data, "label": label,
                              **({"fraud_agents": bad} if f["truth"] and bad else {})}
        elif what == "transaction.received":
            f["kind"] = "tx_received"
            state["received_at"][tx] = t
        elif what in ("risk.decision", "risk.resolution"):
            f.update(kind="tx_decision", decision=DECISION.get(r["decision"], r["decision"]),
                     rule=r.get("rule_id") or r.get("reason_code"))
            if what == "risk.decision":
                if not timed:
                    f["t_start_ns"] = min(t, state["received_at"].get(tx, t))
                if data.get("cycle_account_ids"):
                    after.append({"component": "graph", "kind": "cycle_detected", "span_id": f"cycle-{r['span_id']}",
                                  "agents": data["cycle_account_ids"], "reason": r.get("reason")})
        elif what in ("account.restricted", "account.recovered"):
            f.update(kind="freeze" if what == "account.restricted" else "unfreeze", agents=r.get("agent_ids") or [])
        elif what == "ground_truth.label" and data.get("kind") == "dispute":
            f.update(kind="dispute_filed", truth=data.get("claim_valid"))
        elif what == "qwen.call":
            attempt = r.get("attempt") or data.get("attempt")
            body = {k: v for k, v in data.items() if k not in ("request", "raw_response")}  # not stored twice
            f.update(component="qwen", kind="llm_call", attempt=attempt, response=data.get("raw_response"),
                     request=data.get("request") or {"logged_upstream": False},
                     attrs={"event_type": what, "data": body})
            errors = (data.get("validation") or {}).get("errors") or []
            after.append({"component": "dispute", "kind": "validation", "span_id": f"validation-{r['span_id']}",
                          "decision": VALIDATION.get(r["decision"], r["decision"]), "attempt": attempt,
                          "reason": "; ".join(map(str, errors)) or None})
        elif what == "dispute.final_decision":
            f.update(kind="dispute_decision", decision=r["decision"])
        else:  # every other upstream event, including types added later, shows up in the trace as a step
            f.update(rule=r.get("rule_id") or data.get("tool") or data.get("node") or what, decision=r["decision"])
            state["ended"] = state["ended"] or (what == "run.summary" and r["component"] == "simulator")
        out.append(f)
        out += [{"trace_id": r["trace_id"], "tx_id": tx, "dispute_id": r.get("dispute_id"),
                 "parent_id": r["span_id"], "t_start_ns": t, "t_end_ns": t, **extra} for extra in after]
    return out, len(rows)


def balances(run_dir: str, accounts: dict[str, str]) -> dict:
    """run_end attrs from the simulator's summary.json, keyed by account id and in currency units."""
    try:
        with open(os.path.join(run_dir, "summary.json"), encoding="utf-8") as fh:
            rows = json.load(fh).get("balances", {})
    except (OSError, ValueError):
        return {}
    known = {accounts[a]: b for a, b in rows.items() if a in accounts}
    return {"opening_balances": {a: b["start"] / 100 for a, b in known.items()},
            "balances": {a: b["end"] / 100 for a, b in known.items()}}


def export(run_dir: str, out_path: str, follow: bool = False, poll_s: float = 1.0) -> int:
    obs.configure(out_path)
    state, pending, pos, n, t_end, final = new_state(), [], 0, 0, 0, not follow
    while True:
        try:
            with open(os.path.join(run_dir, "events.jsonl"), "rb") as fh:
                fh.seek(pos)
                chunk = fh.read()
        except FileNotFoundError:
            chunk = b""
        end = chunk.rfind(b"\n") + 1  # a half-written last line waits for the next poll
        pos += end
        pending += [json.loads(line) for line in chunk[:end].split(b"\n") if line.strip()]
        fields, used = convert(pending, final, state)
        for f in fields:
            obs.emit(**f)
            t_end = max(t_end, f["t_end_ns"])
        pending, n = pending[used:], n + len(fields)
        if final:
            break
        if state["ended"]:
            final = True  # the simulator wrote its summary: one last pass, then stop
            continue
        try:
            time.sleep(poll_s)
        except KeyboardInterrupt:
            final = True
    obs.emit("simulator", "run_end", t_start_ns=t_end, t_end_ns=t_end, attrs=balances(run_dir, state["accounts"]))
    return n + 1


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("run_dir", help="a simulator run directory, e.g. runs/town-20261205-174803")
    p.add_argument("--out", help="default: <run_dir>.obs.jsonl, next to the directory")
    p.add_argument("--follow", action="store_true", help="keep reading until the simulator's run.summary, or Ctrl-C")
    a = p.parse_args()
    out = a.out or a.run_dir.rstrip("/") + ".obs.jsonl"
    if os.path.exists(out):
        os.remove(out)  # a derived file: events.jsonl is the record, so a re-export replaces it
    print(out, export(a.run_dir, out, follow=a.follow), "events")
