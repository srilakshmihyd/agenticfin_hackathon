"""Bounded temporal multigraph over settled transfers, fetched on demand.

Only settled transfers enter the graph: pending, held and rejected payments
never do. Instead of loading the whole run, the graph queries one account's
neighbourhood at a time through ``uow.find_transactions``. On MongoDB that uses
the (run, sender, timestamp) and (run, receiver, timestamp) indexes.

Bounds, so a search can never run away:
- a time window (``window``),
- a per-query row cap (``per_query_limit``),
- a total edge budget (``max_edges``) across all queries for one assessment.

When any bound truncates history, ``truncated`` is set and the analysis counts as
incomplete. Incomplete analysis holds the payment.
"""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass, field
from datetime import datetime, timedelta
from typing import Any

from agentcircuit.contracts import Transfer, iso


@dataclass(frozen=True)
class Edge:
    transfer_id: str
    src: str
    dst: str
    amount_cents: int
    at: datetime


def _edge(doc: dict[str, Any]) -> Edge:
    t = Transfer.model_validate(doc)
    return Edge(t.transaction_id, t.sender_id, t.receiver_id, t.amount_cents, t.timestamp)


@dataclass
class TemporalMultigraph:
    uow: Any
    window_start: datetime
    window_end: datetime
    max_edges: int
    per_query_limit: int = 500
    truncated: bool = False
    edge_count: int = 0
    queries: int = 0
    _out: dict[str, list[Edge]] = field(default_factory=dict)
    _in: dict[str, list[Edge]] = field(default_factory=dict)
    _seen: set[str] = field(default_factory=set)

    def _fetch(self, account_id: str, direction: str) -> list[Edge]:
        kw = {"sender_id": account_id} if direction == "out" else {"receiver_id": account_id}
        remaining = self.max_edges - self.edge_count
        if remaining <= 0:
            self.truncated = True
            return []
        limit = min(self.per_query_limit, remaining)
        docs, more = self.uow.find_transactions(
            since=iso(self.window_start), until=iso(self.window_end), limit=limit, **kw
        )
        self.queries += 1
        if more:
            self.truncated = True
        # Oldest first. Transfers settled at the same instant go in idempotency-key order, not id
        # order: the id is a hash of the run id, and edge order decides which cycle is found first.
        docs = sorted(docs, key=lambda d: (d["timestamp"], d.get("idempotency_key", ""), d["transaction_id"]))
        edges = [_edge(d) for d in docs]
        for e in edges:
            if e.transfer_id not in self._seen:
                self._seen.add(e.transfer_id)
                self.edge_count += 1
        return edges

    def _out_edges(self, node: str) -> list[Edge]:
        if node not in self._out:
            self._out[node] = self._fetch(node, "out")
        return self._out[node]

    def _in_edges(self, node: str) -> list[Edge]:
        if node not in self._in:
            self._in[node] = self._fetch(node, "in")
        return self._in[node]

    @property
    def out_edges(self) -> "_Adjacency":
        return _Adjacency(self._out_edges)

    def outgoing(self, node: str, since: datetime) -> list[Edge]:
        return [e for e in self._out_edges(node) if e.at >= since]

    def incoming(self, node: str, since: datetime) -> list[Edge]:
        return [e for e in self._in_edges(node) if e.at >= since]


class _Adjacency:
    """Dict-like view so detectors can keep calling ``g.out_edges.get(node, [])``."""

    def __init__(self, loader: Any) -> None:
        self._loader = loader

    def get(self, node: str, default: Any = None) -> list[Edge]:
        return self._loader(node)


def load_graph(uow: Any, *, now: datetime, window: timedelta, max_edges: int, per_query_limit: int = 500) -> TemporalMultigraph:
    return TemporalMultigraph(
        uow=uow, window_start=now - window, window_end=now, max_edges=max_edges, per_query_limit=per_query_limit
    )
