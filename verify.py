#!/usr/bin/env python3
"""Recompute every headline number from the raw log, sharing no code with obs/.

Standard library only, plain dicts, written separately from obs/metrics.py on
purpose: two implementations that agree are evidence, one implementation
checked against itself is not. tests/test_verify.py and the dashboard both
assert that this file's headline() equals obs.metrics.headline().

    python verify.py runs/a.jsonl                 # print the numbers
    python verify.py runs/a.jsonl runs/b.jsonl    # seeded replay: exit 1 if they differ

The replay comparison covers counts and decisions only. Latencies are wall
time and legitimately differ between two runs of the same seed.
"""

import hashlib
import json
import math
import sys

BAD_LINE = {"kind": "obs_error", "component": "obs", "t_start_ns": 0, "t_end_ns": 0}


def load(path):
    rows = []
    with open(path, encoding="utf-8") as fh:
        for line in fh:
            if not line.endswith("\n"):
                break  # half-written last line of a run still in progress
            if line.strip():
                try:
                    rows.append(json.loads(line))
                except ValueError:
                    rows.append(dict(BAD_LINE))
    return rows


def wilson(k, n):
    if n == 0:
        return None
    z = 1.96
    centre = (k + z * z / 2) / (n + z * z)
    half = z / (n + z * z) * math.sqrt(k * (n - k) / n + z * z / 4)
    return [round(k / n, 6), round(max(0.0, centre - half), 6), round(min(1.0, centre + half), 6)]


def nearest_rank(values, q):
    values = sorted(values)
    for i, v in enumerate(values, start=1):
        if i * 100 >= q * len(values):
            return v


def median(values):
    if not values:
        return None
    values = sorted(values)
    mid = len(values) // 2
    return values[mid] if len(values) % 2 else (values[mid - 1] + values[mid]) / 2


def rates(tp, fp, fn, tn):
    return {"tp": tp, "fp": fp, "fn": fn, "tn": tn,
            "precision": wilson(tp, tp + fp), "recall": wilson(tp, tp + fn), "fpr": wilson(fp, fp + tn)}


def disputes(rows):
    """Outcome counts, and upheld-or-denied against the simulator's label of each claim."""
    claim, ruling = {}, {}
    for r in rows:
        if r["kind"] == "dispute_filed":
            claim[r["dispute_id"]] = r.get("truth")
        elif r["kind"] == "dispute_decision":
            ruling[r.get("dispute_id") or r["span_id"]] = r["decision"]  # the last word on a dispute stands
    n = {"upheld": 0, "denied": 0, "human_review": 0}
    cell = {(truth, side): 0 for truth in (True, False) for side in ("upheld", "denied")}
    labelled = 0
    for key, word in ruling.items():
        side = ("upheld" if word in ("approve_dispute", "refund_payment", "unfreeze_account")
                else "denied" if word in ("reject_dispute", "keep_frozen") else None)
        if side or word == "human_review":
            n[side or "human_review"] += 1
        if claim.get(key) is not None:
            labelled += 1
            if side:
                cell[bool(claim[key]), side] += 1
    counts = {"decided": len(ruling), **n, "labelled": labelled,
              "undecided": sum(1 for key in claim if key not in ruling)}
    return counts, rates(cell[True, "upheld"], cell[False, "upheld"], cell[True, "denied"], cell[False, "denied"])


def headline(rows):
    sent, decision, last, received, frozen, freeze_time = {}, {}, {}, 0, set(), {}
    dispute_counts, dispute_matrix = disputes(rows)
    for r in rows:
        kind = r["kind"]
        if kind == "tx_sent":
            sent[r["tx_id"]] = r
        elif kind == "tx_decision":
            decision.setdefault(r["tx_id"], r)  # the first one times the transaction
            last[r["tx_id"]] = r["decision"]  # the last one is its outcome
        elif kind == "tx_received":
            received += 1
        elif kind == "freeze":
            frozen.update(r["agents"])
            if r.get("tx_id") and r["tx_id"] not in freeze_time:
                freeze_time[r["tx_id"]] = r["t_end_ns"]

    approved = rejected = held = 0
    p_tp = p_fp = p_fn = p_tn = 0
    for tx, word in last.items():
        if tx in sent:
            approved += word == "approve"
            rejected += word == "reject"
            held += word == "hold"
            truth = sent[tx].get("truth")
            if truth is not None:
                p_tp += bool(truth) and word != "approve"
                p_fp += (not truth) and word != "approve"
                p_fn += bool(truth) and word == "approve"
                p_tn += (not truth) and word == "approve"

    agents, fraud = set(), set()
    for s in sent.values():
        agents.update((s["src"], s["dst"]))
        if s.get("truth"):
            fraud.update(s.get("attrs", {}).get("fraud_agents", (s["src"], s["dst"])))
    tp = fp = fn = tn = 0
    for a in agents:
        if a in fraud and a in frozen:
            tp += 1
        elif a in frozen:
            fp += 1
        elif a in fraud:
            fn += 1
        else:
            tn += 1

    rings = {}
    for s in sent.values():  # dicts keep insertion order, so hops stay in send order
        if s.get("truth") and s.get("ring_id"):
            rings.setdefault(s["ring_id"], []).append(s)
    ttd_tx, ttd_ns = [], []
    for hops in rings.values():
        for i, hop in enumerate(hops, start=1):
            if hop["tx_id"] in freeze_time:
                ttd_tx.append(i)
                ttd_ns.append(freeze_time[hop["tx_id"]] - hops[0]["t_start_ns"])
                break

    child_time, samples = {}, {}
    for r in rows:
        if r.get("parent_id"):
            child_time[r["parent_id"]] = child_time.get(r["parent_id"], 0) + r["t_end_ns"] - r["t_start_ns"]
    for r in rows:
        own = r["t_end_ns"] - r["t_start_ns"]
        if own > 0:
            samples.setdefault(r["component"], []).append(max(0, own - child_time.get(r["span_id"], 0)))
    for tx, d in decision.items():
        if tx in sent:
            samples.setdefault("tx_end_to_end", []).append(d["t_end_ns"] - sent[tx]["t_start_ns"])

    return {
        "counts": {
            "events": len(rows), "sent": len(sent), "received": received,
            "decided": approved + rejected + held, "undecided": len(sent) - approved - rejected - held,
            "approved": approved, "rejected": rejected, "held": held,
            "labelled": sum(s.get("truth") is not None for s in sent.values()),
            "frozen_agents": len(frozen),
        },
        "confusion": rates(tp, fp, fn, tn),
        "confusion_tx": rates(p_tp, p_fp, p_fn, p_tn),
        "disputes": dispute_counts,
        "confusion_disputes": dispute_matrix,
        "ttd": {
            "rings": len(rings), "detected": len(ttd_tx),
            "tx_median": median(ttd_tx), "tx_max": max(ttd_tx, default=None),
            "ns_median": median(ttd_ns), "ns_max": max(ttd_ns, default=None),
        },
        "latency_ns": {
            name: {"n": len(xs), "p50": nearest_rank(xs, 50), "p95": nearest_rank(xs, 95), "p99": nearest_rank(xs, 99)}
            for name, xs in sorted(samples.items())
        },
    }


def deterministic(h):
    return {
        "counts": h["counts"], "confusion": h["confusion"], "confusion_tx": h["confusion_tx"],
        "disputes": h["disputes"], "confusion_disputes": h["confusion_disputes"],
        "ttd": {k: v for k, v in h["ttd"].items() if not k.startswith("ns_")},
        "latency_n": {name: row["n"] for name, row in h["latency_ns"].items()},
    }


def digest(obj):
    return hashlib.sha256(json.dumps(obj, sort_keys=True).encode()).hexdigest()[:16]


if __name__ == "__main__":
    if len(sys.argv) not in (2, 3):
        raise SystemExit(__doc__)
    results = [headline(load(p)) for p in sys.argv[1:]]
    print(json.dumps(results[0], indent=2))
    for path, h in zip(sys.argv[1:], results):
        print(f"{path}  deterministic={digest(deterministic(h))}  full={digest(h)}")
    if len(results) == 2:
        same = deterministic(results[0]) == deterministic(results[1])
        print("REPLAY OK: identical counts, confusion matrices and time-to-detect" if same else "REPLAY MISMATCH")
        sys.exit(0 if same else 1)
