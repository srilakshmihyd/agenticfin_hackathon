"""The town simulator's own account of a run: who did what, and what it knows to be true.

    python -m obs.town runs/town-20261205-174803    # print the report; exit 1 if it disagrees with summary.json

Input is runs/<run id>/sim_events.jsonl, the simulator's own log, read as it
is. The shared event log holds payments and labels only (its EventType has no
marketplace events), so offers, requests, deliveries, memos and check-ins exist
nowhere else. Nothing here imports the simulator.

Pure functions of the rows, like metrics.py. The dashboard's town page only
formats what report() returns.

Definitions:
- A CHECK-IN is one `decision` row: an agent looked at its phone and chose 0 to
  3 actions. An ACTION is one `action` row; it failed when the simulator
  refused it (`ok` is false).
- A payment row carries the bank's decision AT SUBMISSION. Money moved only if
  that decision was APPROVED: a held payment is never released. So an agent's
  "paid" and "received" count approved payments only.
- Truth is the simulator's label on the payment row (label, scheme,
  initiated_by). The bank never sees it.
- Times are the simulator's clock, not the wall clock: a run covers days of
  town time in seconds of ours.
- Amounts stay integer cents here; the dashboard converts for display.

What proves it: reconcile() compares these counts with the simulator's
summary.json, which the simulator computes from its in-memory state and not
from this log.
"""

from __future__ import annotations

import json
import os
import sys
from collections import Counter

from obs.invariants import Check

BAD_ROW = {"kind": "bad_line"}
FEED = 40  # actions kept for the "latest activity" table


class RawTail:
    """Incremental reader of a JSONL file as plain dicts. A line that does not parse becomes BAD_ROW."""

    def __init__(self, path: str) -> None:
        self.path, self.pos = path, 0

    def poll(self) -> list[dict]:
        try:
            with open(self.path, "rb") as fh:
                fh.seek(self.pos)
                chunk = fh.read()
        except OSError:
            return []
        end = chunk.rfind(b"\n") + 1  # a half-written last line waits for the next poll
        self.pos += end
        out = []
        for line in chunk[:end].split(b"\n"):
            if line.strip():
                try:
                    row = json.loads(line)
                except ValueError:
                    row = None
                out.append(row if isinstance(row, dict) and "kind" in row else dict(BAD_ROW))
        return out


def run_dir(log_path: str) -> str:
    """The simulator's run directory for a run log: runs/x.obs.jsonl and runs/x.jsonl both belong to runs/x."""
    return log_path.removesuffix(".jsonl").removesuffix(".obs")


def load_summary(directory: str) -> dict | None:
    try:
        with open(os.path.join(directory, "summary.json"), encoding="utf-8") as fh:
            return json.load(fh)
    except (OSError, ValueError):
        return None


def _words(action: dict) -> str | None:
    """What the agent wrote, whichever field this action type keeps it in."""
    return action.get("memo") or action.get("service") or action.get("dispute_description")


def report(rows: list[dict]) -> dict:
    start = next((r for r in rows if r["kind"] == "run.start"), {})
    end = next((r for r in rows if r["kind"] == "run.end"), None)
    who: dict[str, dict] = {}

    def agent(name: str) -> dict:
        return who.setdefault(name, {"agent": name, "role": (start.get("agents") or {}).get(name), "check_ins": 0,
                                     "actions": 0, "failed": 0, "payments": 0, "paid_cents": 0, "received_cents": 0,
                                     "disputes": 0})

    for name in start.get("agents") or {}:
        agent(name)
    by_type: dict[str, dict] = {}
    truth: dict[tuple, dict] = {}
    edges: dict[tuple, dict] = {}
    feed: list[dict] = []
    for r in rows:
        kind = r["kind"]
        if kind == "decision":
            agent(r["agent"])["check_ins"] += 1
        elif kind == "action":
            a, act = agent(r["agent"]), r.get("action") or {}
            a["actions"] += 1
            a["failed"] += not r.get("ok")
            a["disputes"] += act.get("type") == "dispute" and bool(r.get("ok"))
            row = by_type.setdefault(act.get("type"), {"type": act.get("type"), "n": 0, "failed": 0})
            row["n"] += 1
            row["failed"] += not r.get("ok")
            feed.append({"t": r["t"], "agent": r["agent"], "type": act.get("type"), "target": act.get("target"),
                         "amount_cents": act.get("amount_cents"), "words": _words(act), "result": r.get("result"),
                         "ok": bool(r.get("ok"))})
        elif kind == "payment":
            moved = r["decision"] == "APPROVED"
            agent(r["sender"])["payments"] += 1
            agent(r["sender"])["paid_cents"] += r["amount_cents"] * moved
            agent(r["receiver"])["received_cents"] += r["amount_cents"] * moved
            t = truth.setdefault((r.get("label"), r.get("scheme"), r.get("initiated_by")), {
                "label": r.get("label"), "scheme": r.get("scheme"), "initiated_by": r.get("initiated_by"),
                "n": 0, "cents": 0})
            t["n"] += 1
            t["cents"] += r["amount_cents"]
            e = edges.setdefault((r["sender"], r["receiver"]), {"src": r["sender"], "dst": r["receiver"], "n": 0,
                                                                 "cents": 0, "fraud": 0})
            e["n"] += 1
            e["cents"] += r["amount_cents"]
            e["fraud"] += r.get("label") == "fraud"
    n = Counter(r["kind"] for r in rows)
    return {
        "run": {"seed": start.get("seed"), "max_actions": start.get("max_actions"),
                "t_first": rows[0].get("t") if rows else None, "t_last": rows[-1].get("t") if rows else None,
                "ended": end is not None, "stop_reason": (end or {}).get("stop_reason")},
        "counts": {"agents": len(who), "check_ins": n["decision"], "actions": n["action"],
                   "failed_actions": sum(a["failed"] for a in who.values()), "payments": n["payment"],
                   "compromises": n["compromise"], "disputes_filed": n["dispute.filed"],
                   "disputes_decided": n["dispute.decided"], "bad_lines": n["bad_line"]},
        "roster": sorted(who.values(), key=lambda a: (a["role"] != "honest", a["role"] or "", a["agent"])),
        "actions": sorted(by_type.values(), key=lambda row: -row["n"]),
        "truth": sorted(truth.values(), key=lambda t: -t["n"]),
        "edges": sorted(edges.values(), key=lambda e: -e["cents"]),
        "feed": feed[-FEED:][::-1],
    }


def reconcile(rep: dict, summary: dict | None) -> Check:
    """The town page's counts against the simulator's own summary.json. PENDING until the simulator has written one."""
    name = "town activity matches the simulator's summary"
    if summary is None:
        return Check(name, None, "the simulator writes summary.json when the run ends", [])
    mine = {"actions": rep["counts"]["actions"], "failed actions": rep["counts"]["failed_actions"],
            "payments": rep["counts"]["payments"], "compromises": rep["counts"]["compromises"],
            "actions by type": {row["type"]: row["n"] for row in rep["actions"]}}
    theirs = {"actions": summary.get("actions"), "failed actions": summary.get("failed_actions"),
              "payments": (summary.get("payments") or {}).get("total"),
              "compromises": len(summary.get("compromises") or []),
              "actions by type": summary.get("actions_by_type") or {}}
    off = [f"{k}: this page {mine[k]}, summary {theirs[k]}" for k in mine if mine[k] != theirs[k]]
    return Check(name, not off, "; ".join(off), [])


def read(path: str) -> list[dict]:
    return RawTail(path).poll()


if __name__ == "__main__":
    directory = sys.argv[1].rstrip("/")
    rep = report(read(os.path.join(directory, "sim_events.jsonl")))
    check = reconcile(rep, load_summary(directory))
    print(json.dumps({k: rep[k] for k in ("run", "counts", "actions", "truth")}, indent=2))
    print(check.name, {True: "PASS", False: "FAIL", None: "PENDING"}[check.ok], check.detail)
    sys.exit(1 if check.ok is False else 0)
