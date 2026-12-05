"""Per-decision provenance: turn the flat log into the story of one transaction.

Pure functions, no Streamlit, so the dashboard stays a renderer and these can
be tested directly. Nothing here consults anything but the events: the cycle
subgraph is rebuilt from tx_sent lines, not taken from the detector's word.
"""

from __future__ import annotations

from collections import defaultdict

from obs.events import Event
from obs.invariants import Check


def key(e: Event) -> str:
    """What to hand trace() to see this event's story. Not every freeze or dispute
    has a payment behind it; those are found by their trace id instead."""
    return e.tx_id or e.trace_id


def trace(events: list[Event], tx_id: str) -> list[tuple[int, Event]]:
    """(depth, event) in tree order, for a transaction id or a trace id. A child logged
    before its parent (spans are written on exit) or whose parent is missing is shown
    as a root, never dropped."""
    mine = sorted((e for e in events if tx_id is not None and tx_id in (e.tx_id, e.trace_id)),
                  key=lambda e: (e.t_start_ns, e.seq))
    ids = {e.span_id for e in mine}
    kids: dict[str | None, list[Event]] = defaultdict(list)
    for e in mine:
        kids[e.parent_id if e.parent_id in ids else None].append(e)
    out: list[tuple[int, Event]] = []
    walked: set[str | None] = set()

    def walk(parent: str | None, depth: int) -> None:
        if parent in walked:  # a duplicated span must not duplicate its subtree
            return
        walked.add(parent)
        for e in kids[parent]:
            out.append((depth, e))
            walk(e.span_id, depth + 1)

    walk(None, 0)
    return out


def cycle_edges(events: list[Event], cycle: Event) -> list[dict]:
    """The subgraph only: transactions among the flagged agents, up to the moment of detection."""
    members = set(cycle.agents)
    ring = set(zip(cycle.agents, cycle.agents[1:] + cycle.agents[:1]))
    return [
        {"tx_id": e.tx_id, "src": e.src, "dst": e.dst, "amount": e.amount, "on_cycle": (e.src, e.dst) in ring}
        for e in events
        if e.kind == "tx_sent" and e.src in members and e.dst in members and e.t_start_ns <= cycle.t_end_ns
    ]


def groups(events: list[Event], checks: list[Check]) -> dict[str, dict[str, str]]:
    """What the picker offers: group name -> {label: transaction or trace id}. Empty groups are omitted.
    A dispute is listed under its own id, so two disputes never share an entry."""
    sent = [e.tx_id for e in events if e.kind == "tx_sent"]
    known = set(sent)
    retried = {e.dispute_id or e.tx_id for e in events if e.kind == "llm_call" and (e.attempt or 1) > 1}
    out = {
        "Invariant violations": {tx: tx for c in checks if c.ok is False for tx in c.offenders if tx in known},
        "Frozen agents": {f"{a}  (frozen by {e.tx_id or 'no single payment'})": key(e)
                          for e in events if e.kind == "freeze" for a in e.agents},
        "Flagged cycles": {e.tx_id: e.tx_id for e in events if e.kind == "cycle_detected"},
        "Disputes": {f"{d}  ({e.decision}{', retried' if d in retried else ''})": key(e)
                     for e in events if e.kind == "dispute_decision" for d in [e.dispute_id or e.tx_id]},
        **{f"{title} (latest 200)": {e.tx_id: e.tx_id for e in [e for e in events if e.kind == "tx_decision"
                                                                 and e.decision == word][-200:]}
           for title, word in (("Rejected", "reject"), ("Held", "hold"))},
        "All transactions (latest 200)": {tx: tx for tx in sent[-200:]},
    }
    return {name: items for name, items in out.items() if items}
