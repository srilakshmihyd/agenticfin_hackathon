"""MongoDB store for the simulator's own data.

The risk service owns its collections (accounts, payment_requests, transactions,
decisions, investigations, ...) and refuses any other name. The simulator
writes to its own `sim_*` collections in the same database:

  sim_runs       one document per run: config, roster with ground-truth roles, final summary
  sim_events     the simulator log (decisions, actions, payments, disputes, compromises)
  sim_event_log  a mirror of the shared team event log (transaction.sent,
                 ground_truth.label, risk.*, investigation.*, dispute.*), so labels
                 and risk decisions can be joined on transaction_id with a query
  sim_disputes   one document per dispute: the request and response exactly as
                 exchanged with the dispute desk, status, what was applied, ground truth

Every document carries `run_id`. Writes are buffered and flushed in batches.
"""

from __future__ import annotations

import json
from datetime import datetime, timezone
from typing import Any


def _plain(doc: dict[str, Any]) -> dict[str, Any]:
    """JSON round trip: datetimes and other objects become strings Mongo can store."""
    return json.loads(json.dumps(doc, default=str))


class MongoSimStore:
    RUNS, EVENTS, TEAM, DISPUTES = "sim_runs", "sim_events", "sim_event_log", "sim_disputes"

    def __init__(self, client: Any, database: str, run_id: str, batch: int = 200) -> None:
        from pymongo import ASCENDING

        self.db = client[database]
        self.database = database
        self.run_id = run_id
        self.batch = batch
        self._buf: dict[str, list[dict[str, Any]]] = {self.EVENTS: [], self.TEAM: []}
        self._seq = 0
        self.db[self.EVENTS].create_index([("run_id", ASCENDING), ("seq", ASCENDING)], unique=True)
        self.db[self.EVENTS].create_index([("run_id", ASCENDING), ("kind", ASCENDING)])
        self.db[self.TEAM].create_index([("run_id", ASCENDING), ("event_type", ASCENDING)])
        self.db[self.TEAM].create_index([("run_id", ASCENDING), ("transaction_id", ASCENDING)])
        self.db[self.DISPUTES].create_index([("run_id", ASCENDING), ("dispute_id", ASCENDING)], unique=True)

    def start_run(self, config: dict[str, Any], roster: list[dict[str, Any]]) -> None:
        self.db[self.RUNS].replace_one(
            {"_id": self.run_id},
            _plain({"_id": self.run_id, "status": "running", "started_at": datetime.now(timezone.utc),
                    "config": config, "agents": roster}),
            upsert=True,
        )

    def add_sim_event(self, doc: dict[str, Any]) -> None:
        self._seq += 1
        self._buf[self.EVENTS].append(_plain({"run_id": self.run_id, "seq": self._seq, **doc}))
        if len(self._buf[self.EVENTS]) >= self.batch:
            self.flush()

    def add_team_events(self, events: list[dict[str, Any]]) -> None:
        self._buf[self.TEAM].extend(_plain(e) for e in events)
        if len(self._buf[self.TEAM]) >= self.batch:
            self.flush()

    def upsert_dispute(self, record: dict[str, Any]) -> None:
        self.db[self.DISPUTES].replace_one({"run_id": self.run_id, "dispute_id": record["dispute_id"]},
                                           _plain({**record, "run_id": self.run_id}), upsert=True)

    def flush(self) -> None:
        for coll, docs in self._buf.items():
            if docs:
                self.db[coll].insert_many(docs, ordered=False)
                docs.clear()

    def finish_run(self, summary: dict[str, Any]) -> None:
        self.flush()
        self.db[self.RUNS].update_one(
            {"_id": self.run_id},
            {"$set": _plain({"status": "finished", "finished_at": datetime.now(timezone.utc), "summary": summary})},
        )
