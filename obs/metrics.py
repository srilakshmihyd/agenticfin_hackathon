"""Headline numbers, as pure functions of the event list.

Inputs are the log and nothing else. Ground truth is the simulator's own
label on each tx_sent event (truth, ring_id), so it is in the log too.

Definitions, fixed here and repeated independently in verify.py:
- There are two confusion matrices, because pipelines act at two levels.
  AGENTS: a fraud agent is the src or dst of a transaction labelled fraud, or
  only the agents listed in that transaction's attrs["fraud_agents"] when the
  simulator says who was the victim. A flagged agent is named in a freeze.
  Universe: every agent that appears in a tx_sent.
  PAYMENTS: a labelled, decided transaction is flagged when its outcome is
  anything but approve. Read it with care on a pipeline that freezes agents:
  a clean payment blocked for touching a frozen account counts against it.
  DISPUTES: a dispute whose filing carries the simulator's label (was the
  claim true?) and that was decided one way or the other. Upheld means the
  claimant got what they asked for; denied means they did not. A dispute sent
  to human review is counted, and is in neither row of the matrix. Precision
  here is the share of upheld claims that were true.
- A transaction's outcome is its LAST decision (a hold may end in a reject).
  Its latency is measured to its FIRST.
- Latency is SELF time: a span's duration minus its direct children's. That is
  what keeps Qwen and Gemini out of the risk and dispute numbers.
- Percentiles are nearest-rank: no interpolation, so every reported latency is
  a value that was actually observed. With n < 100, p99 is the maximum.
- Time to detect, per fraud ring: from its first hop being sent to the first
  freeze triggered by one of its own hops. A ring that is never detected is
  counted as undetected, never silently dropped from the summary.
- Durations stay integer nanoseconds here; the dashboard converts for display.
"""

from __future__ import annotations

import math
import statistics
from collections import defaultdict

from obs.events import Event

Z = 1.96  # 95% two-sided
UPHELD = {"approve_dispute", "refund_payment", "unfreeze_account"}
DENIED = {"reject_dispute", "keep_frozen"}


def wilson(k: int, n: int) -> list[float] | None:
    """[point estimate, low, high]. Wilson, not the normal approximation: it stays
    inside [0, 1] and behaves at k=0 or k=n, which small agent counts hit."""
    if n == 0:
        return None
    p = k / n
    denom = 1 + Z * Z / n
    mid = (p + Z * Z / (2 * n)) / denom
    half = Z * math.sqrt(p * (1 - p) / n + Z * Z / (4 * n * n)) / denom
    return [round(p, 6), round(max(0.0, mid - half), 6), round(min(1.0, mid + half), 6)]


def percentile(sorted_xs: list[int], q: int) -> int:
    rank = -(-q * len(sorted_xs) // 100)  # ceil without floats
    return sorted_xs[max(rank, 1) - 1]


def confusion(truth: set[str], flagged: set[str], universe: set[str]) -> dict:
    tp, fp = len(truth & flagged & universe), len((flagged - truth) & universe)
    fn = len((truth - flagged) & universe)
    tn = len(universe) - tp - fp - fn
    return {
        "tp": tp, "fp": fp, "fn": fn, "tn": tn,
        "precision": wilson(tp, tp + fp), "recall": wilson(tp, tp + fn), "fpr": wilson(fp, fp + tn),
    }


def first_decisions(events: list[Event]) -> dict[str, Event]:
    out: dict[str, Event] = {}
    for e in events:
        if e.kind == "tx_decision":
            out.setdefault(e.tx_id, e)
    return out


def outcomes(events: list[Event]) -> dict[str, str]:
    return {e.tx_id: e.decision for e in events if e.kind == "tx_decision"}


def latency(events: list[Event]) -> dict[str, dict[str, int]]:
    child_ns: dict[str, int] = defaultdict(int)
    for e in events:
        if e.parent_id:
            child_ns[e.parent_id] += e.t_end_ns - e.t_start_ns
    samples: dict[str, list[int]] = defaultdict(list)
    for e in events:
        if e.t_end_ns > e.t_start_ns:
            samples[e.component].append(max(0, e.t_end_ns - e.t_start_ns - child_ns[e.span_id]))
    sent = {e.tx_id: e for e in events if e.kind == "tx_sent"}
    for tx, d in first_decisions(events).items():
        if tx in sent:
            samples["tx_end_to_end"].append(d.t_end_ns - sent[tx].t_start_ns)
    out = {}
    for name, xs in sorted(samples.items()):
        xs.sort()
        out[name] = {"n": len(xs), "p50": percentile(xs, 50), "p95": percentile(xs, 95), "p99": percentile(xs, 99)}
    return out


def ttd_rows(events: list[Event]) -> list[dict]:
    """One row per fraud ring; tx and ns are None if it was never detected."""
    freeze_at: dict[str, int] = {}
    for e in events:
        if e.kind == "freeze" and e.tx_id:
            freeze_at.setdefault(e.tx_id, e.t_end_ns)
    rings: dict[str, list[Event]] = defaultdict(list)
    for e in events:
        if e.kind == "tx_sent" and e.truth and e.ring_id:
            rings[e.ring_id].append(e)
    rows = []
    for ring_id, hops in sorted(rings.items()):
        hit = next((i for i, h in enumerate(hops) if h.tx_id in freeze_at), None)
        rows.append({
            "ring_id": ring_id, "hops": len(hops),
            "tx": None if hit is None else hit + 1,
            "ns": None if hit is None else freeze_at[hops[hit].tx_id] - hops[0].t_start_ns,
            "detected_by": None if hit is None else hops[hit].tx_id,
        })
    return rows


def headline(events: list[Event]) -> dict:
    """Every number the dashboard shows as a headline. verify.py must reproduce this exactly."""
    sent = {e.tx_id: e for e in events if e.kind == "tx_sent"}
    outcome = outcomes(events)
    decided = set(outcome) & set(sent)
    fraud_agents = {a for e in sent.values() if e.truth for a in e.attrs.get("fraud_agents", (e.src, e.dst))}
    labelled = {t for t in decided if sent[t].truth is not None}
    fraud_tx = {t for t in labelled if sent[t].truth}
    blocked = {t for t in labelled if outcome[t] != "approve"}
    frozen = {a for e in events if e.kind == "freeze" for a in e.agents}
    all_agents = {a for e in sent.values() for a in (e.src, e.dst)}
    filed = {e.dispute_id: e for e in events if e.kind == "dispute_filed"}
    ruling = {e.dispute_id or e.span_id: e.decision for e in events if e.kind == "dispute_decision"}
    upheld = {d for d, word in ruling.items() if word in UPHELD}
    denied = {d for d, word in ruling.items() if word in DENIED}
    told = {d for d in ruling if d in filed and filed[d].truth is not None}
    rows = ttd_rows(events)
    tx = [r["tx"] for r in rows if r["tx"] is not None]
    ns = [r["ns"] for r in rows if r["ns"] is not None]
    return {
        "counts": {
            "events": len(events), "sent": len(sent),
            "received": sum(e.kind == "tx_received" for e in events),
            "decided": len(decided), "undecided": len(sent) - len(decided),
            "approved": sum(outcome[t] == "approve" for t in decided),
            "rejected": sum(outcome[t] == "reject" for t in decided),
            "held": sum(outcome[t] == "hold" for t in decided),
            "labelled": sum(e.truth is not None for e in sent.values()),
            "frozen_agents": len(frozen),
        },
        "confusion": confusion(fraud_agents, frozen, all_agents),
        "confusion_tx": confusion(fraud_tx, blocked, labelled),
        "disputes": {
            "decided": len(ruling), "upheld": len(upheld), "denied": len(denied),
            "human_review": sum(word == "human_review" for word in ruling.values()),
            "labelled": len(told), "undecided": len(set(filed) - set(ruling)),
        },
        "confusion_disputes": confusion({d for d in told if filed[d].truth}, upheld, told & (upheld | denied)),
        "ttd": {
            "rings": len(rows), "detected": len(tx),
            "tx_median": statistics.median(tx) if tx else None, "tx_max": max(tx, default=None),
            "ns_median": statistics.median(ns) if ns else None, "ns_max": max(ns, default=None),
        },
        "latency_ns": latency(events),
    }


def deterministic(h: dict) -> dict:
    """The part of headline() that a seeded re-run must reproduce exactly: everything
    that is a count or a decision. Wall-time numbers are excluded by construction."""
    return {
        "counts": h["counts"], "confusion": h["confusion"], "confusion_tx": h["confusion_tx"],
        "disputes": h["disputes"], "confusion_disputes": h["confusion_disputes"],
        "ttd": {k: v for k, v in h["ttd"].items() if not k.startswith("ns_")},
        "latency_n": {name: row["n"] for name, row in h["latency_ns"].items()},
    }
