"""Run-isolated repository.

Contract (shared by both backends):

- ``atomic(run, operation)`` is the only mutation path. ``operation`` is a pure,
  bounded, retry-safe callable ``(uow) -> result``. It must make no model,
  network or research calls, because it may be retried.
- ``read(run)`` is a snapshot read of one run.
- Every query is scoped to one ``simulation_run_id``. Cross-run reads are impossible.
- Documents are ``{simulation_run_id, record_id, data}``.

MongoDB backend:
- Step 1: upsert ``simulation_runs {_id: run}`` with ``$setOnInsert {version: 0}``
  outside the callback.
- Step 2: inside ``with_transaction``, ``$inc`` the run's version. That write
  conflict serialises concurrent callbacks for the run.
- Step 3: read the whole run with snapshot read concern, run the operation on a
  deep copy, then write only changed records (replace_one upsert) and delete removed ones.
- Commit with majority write concern and ``max_commit_time_ms=5000``.
- PyMongoError maps to ``DATABASE_TRANSACTION_FAILED`` (writes) or
  ``DATABASE_UNAVAILABLE`` (reads). There is no fallback to memory.

The ``transactions`` collection is read lazily. Every other collection is still
read for the whole run. Transactions are queried through the sender/receiver time
indexes (``find_transactions``), inside the same snapshot session, and the unit of
work's own uncommitted writes are overlaid on the results.
"""

from __future__ import annotations

import copy
import threading
from contextlib import contextmanager
from typing import Any, Callable, Iterator, Optional, TypeVar

from agentcircuit.shared.errors import ReadOnlyError, RepositoryError, ServiceError

T = TypeVar("T")

# One collection per domain record type.
COLLECTIONS = frozenset(
    {
        "accounts",
        "payment_requests",
        "transactions",
        "idempotency_keys",
        "risk_reports",
        "investigations",
        "evidence",
        "hold_queue",
        "restrictions",
        "violations",
        "flagged_relationships",
        "daily_totals",
        "decisions",
        "audit_events",
    }
)


# Collections that are queried on demand instead of loaded with the run.
LAZY_COLLECTIONS = frozenset({"transactions"})


def _check_coll(coll: str) -> None:
    if coll not in COLLECTIONS:
        raise RepositoryError(f"unknown collection {coll!r}", code="UNKNOWN_COLLECTION")


def _matches(doc: dict[str, Any], predicate: Any, eq: dict[str, Any]) -> bool:
    for k, v in eq.items():
        if doc.get(k) != v:
            return False
    return predicate is None or bool(predicate(doc))


class UnitOfWork:
    """Read/write view of one run. Used by both backends.

    Writes are recorded as a dirty set. The backend persists only what changed.
    Collections in ``lazy`` are not preloaded: reads go to ``source`` and the
    unit's own writes (held in ``_state``) are overlaid on the result.
    """

    def __init__(
        self,
        run_id: str,
        state: dict[str, dict[str, dict[str, Any]]],
        writable: bool,
        *,
        source: Any = None,
        lazy: frozenset = frozenset(),
    ) -> None:
        self.run_id = run_id
        self._state = state
        self._writable = writable
        self._source = source
        self._lazy = lazy if source is not None else frozenset()
        self.dirty: set[tuple[str, str]] = set()
        self.deleted: set[tuple[str, str]] = set()

    def _require_write(self) -> None:
        if not self._writable:
            raise ReadOnlyError()

    def get(self, coll: str, key: str) -> Optional[dict[str, Any]]:
        _check_coll(coll)
        local = self._state.get(coll, {})
        if key in local:
            return copy.deepcopy(local[key])
        if coll in self._lazy and (coll, key) not in self.deleted:
            doc = self._source.get(coll, key)
            return copy.deepcopy(doc) if doc is not None else None
        return None

    def put(self, coll: str, key: str, doc: dict[str, Any]) -> None:
        _check_coll(coll)
        self._require_write()
        if doc.get("run_id", self.run_id) != self.run_id:
            raise RepositoryError("document run_id does not match the unit of work", code="RUN_MISMATCH")
        self._state.setdefault(coll, {})[key] = copy.deepcopy(doc)
        self.dirty.add((coll, key))
        self.deleted.discard((coll, key))

    def delete(self, coll: str, key: str) -> None:
        _check_coll(coll)
        self._require_write()
        removed = self._state.get(coll, {}).pop(key, None) is not None
        if removed or coll in self._lazy:
            self.deleted.add((coll, key))
            self.dirty.discard((coll, key))

    def _merged(self, coll: str, base: dict[str, dict[str, Any]]) -> dict[str, dict[str, Any]]:
        merged = dict(base)
        for key in [k for (c, k) in self.deleted if c == coll]:
            merged.pop(key, None)
        merged.update(self._state.get(coll, {}))
        return merged

    def find(self, coll: str, predicate: Any = None, **eq: Any) -> list[dict[str, Any]]:
        _check_coll(coll)
        if coll in self._lazy:  # correct but not indexed: use find_transactions for hot paths
            docs = self._merged(coll, dict(self._source.query(coll, {}, None, None)))
        else:
            docs = self._state.get(coll, {})
        return [copy.deepcopy(d) for d in docs.values() if _matches(d, predicate, eq)]

    def find_transactions(
        self,
        *,
        account_id: Optional[str] = None,
        sender_id: Optional[str] = None,
        receiver_id: Optional[str] = None,
        since: Optional[str] = None,
        until: Optional[str] = None,
        limit: int = 1000,
    ) -> tuple[list[dict[str, Any]], bool]:
        """Settled transactions, newest first, bounded by ``limit``.

        ``since``/``until`` are fixed-width UTC ISO strings. ``account_id`` matches
        sender or receiver. Returns ``(docs, truncated)``; ``truncated`` means more
        rows matched than ``limit``. Uses the sender/receiver time indexes on MongoDB.
        """

        def match(d: dict[str, Any]) -> bool:
            if sender_id is not None and d.get("sender_id") != sender_id:
                return False
            if receiver_id is not None and d.get("receiver_id") != receiver_id:
                return False
            if account_id is not None and account_id not in (d.get("sender_id"), d.get("receiver_id")):
                return False
            ts = d.get("timestamp", "")
            return (since is None or ts >= since) and (until is None or ts <= until)

        if self._source is not None and "transactions" in self._lazy:
            flt = build_transaction_filter(self.run_id, account_id, sender_id, receiver_id, since, until)
            base = dict(self._source.query("transactions", flt, [("data.timestamp", -1)], limit + 1))
            docs = self._merged("transactions", base)
        else:
            docs = self._state.get("transactions", {})
        rows = [d for d in docs.values() if match(d)]
        rows.sort(key=lambda d: (d["timestamp"], d["transaction_id"]), reverse=True)
        truncated = len(rows) > limit
        return [copy.deepcopy(d) for d in rows[:limit]], truncated


def build_transaction_filter(
    run_id: str,
    account_id: Optional[str],
    sender_id: Optional[str],
    receiver_id: Optional[str],
    since: Optional[str],
    until: Optional[str],
) -> dict[str, Any]:
    """MongoDB filter for transactions. Shaped to match the sender/receiver time indexes."""
    flt: dict[str, Any] = {"simulation_run_id": run_id}
    if sender_id is not None:
        flt["data.sender_id"] = sender_id
    if receiver_id is not None:
        flt["data.receiver_id"] = receiver_id
    if account_id is not None:
        flt["$or"] = [{"data.sender_id": account_id}, {"data.receiver_id": account_id}]
    rng: dict[str, str] = {}
    if since is not None:
        rng["$gte"] = since
    if until is not None:
        rng["$lte"] = until
    if rng:
        flt["data.timestamp"] = rng
    return flt


def _snapshot(state: dict[str, dict[str, dict[str, Any]]]) -> dict[str, dict[str, dict[str, Any]]]:
    return copy.deepcopy(state)


# Event types the investigator may never read: simulator ground truth and summaries.
EVENT_SEARCH_EXCLUDED = frozenset({"ground_truth.label", "run.summary"})
EVENT_SEARCH_FIELDS = ("event_type", "component", "decision", "reason_code", "rule_id", "transaction_id",
                       "investigation_id", "sender_id", "receiver_id", "amount_cents", "recorded_at_ns")


def _safe_event(doc: dict[str, Any]) -> dict[str, Any]:
    """Only whitelisted scalar fields. ``data`` (memos, simulator labels) is never returned."""
    return {k: doc.get(k) for k in EVENT_SEARCH_FIELDS}


class InMemoryRepository:
    """Development and test backend. State lives in this process only.

    It mirrors the MongoDB contract: a per-run lock stands in for the run fence,
    and the operation runs on a copy that is committed only on success.
    """

    backend = "memory"

    def __init__(self) -> None:
        self._runs: dict[str, dict[str, dict[str, dict[str, Any]]]] = {}
        self._locks: dict[str, threading.RLock] = {}
        self._guard = threading.Lock()

    def _lock(self, run_id: str) -> threading.RLock:
        with self._guard:
            return self._locks.setdefault(run_id, threading.RLock())

    @contextmanager
    def read(self, run_id: str) -> Iterator[UnitOfWork]:
        with self._lock(run_id):
            snapshot = _snapshot(self._runs.get(run_id, {}))
        yield UnitOfWork(run_id, snapshot, writable=False)

    def find_events(self, run_id: str, *, event_type: Optional[str] = None, account_id: Optional[str] = None,
                    transaction_id: Optional[str] = None, limit: int = 50) -> list[dict[str, Any]]:
        """Audit events for one run (test seed: ``self.event_log[run_id]``). Newest first."""
        rows = [e for e in getattr(self, "event_log", {}).get(run_id, [])
                if e.get("event_type") not in EVENT_SEARCH_EXCLUDED
                and (event_type is None or e.get("event_type") == event_type)
                and (account_id is None or account_id in (e.get("sender_id"), e.get("receiver_id")))
                and (transaction_id is None or e.get("transaction_id") == transaction_id)]
        rows.sort(key=lambda e: e.get("recorded_at_ns", 0), reverse=True)
        return [_safe_event(e) for e in rows[:limit]]

    def atomic(self, run_id: str, operation: Callable[[UnitOfWork], T]) -> T:
        with self._lock(run_id):
            working = _snapshot(self._runs.get(run_id, {}))
            uow = UnitOfWork(run_id, working, writable=True)
            result = operation(uow)  # an exception discards `working`: rollback
            self._runs[run_id] = working
            return result



# --------------------------------------------------------------------- MongoDB


class _MongoSource:
    """Reads lazy collections inside one snapshot session, scoped to one run."""

    def __init__(self, repo: "MongoRepository", session: Any, run_id: str) -> None:
        self._repo, self._session, self._run_id = repo, session, run_id

    def get(self, coll: str, key: str) -> Optional[dict[str, Any]]:
        row = self._repo._coll(coll).find_one(
            {"simulation_run_id": self._run_id, "record_id": key}, session=self._session
        )
        return row["data"] if row else None

    def query(self, coll: str, flt: dict[str, Any], sort: Any, limit: Optional[int]) -> list[tuple[str, dict[str, Any]]]:
        flt = dict(flt) if flt else {"simulation_run_id": self._run_id}
        if flt.get("simulation_run_id") != self._run_id:  # never read across runs
            raise RepositoryError("query is not scoped to this run", code="RUN_MISMATCH")
        cur = self._repo._coll(coll).find(flt, session=self._session)
        if sort:
            cur = cur.sort(sort)
        if limit:
            cur = cur.limit(limit)
        return [(row["record_id"], row["data"]) for row in cur]


class MongoRepository:
    """MongoDB backend. Requires a replica set, a sharded cluster or Atlas.

    Construct through ``agentcircuit.shared.database.create_repository``, which
    runs the topology and index checks. Constructing it directly does not.
    """

    backend = "mongodb"

    RUNS = "simulation_runs"

    def __init__(self, client: Any, database: str) -> None:
        from pymongo.errors import PyMongoError

        self._client = client
        self._db = client[database]
        self._runs = self._db[self.RUNS]
        self._PyMongoError = PyMongoError

    def _coll(self, coll: str) -> Any:
        _check_coll(coll)
        return self._db[coll]  # one collection per record type

    # -- mapping --------------------------------------------------------------

    def _map_write(self, exc: Exception) -> ServiceError:
        return ServiceError("DATABASE_TRANSACTION_FAILED", type(exc).__name__)

    def _map_read(self, exc: Exception) -> ServiceError:
        return ServiceError("DATABASE_UNAVAILABLE", type(exc).__name__)

    # -- helpers --------------------------------------------------------------

    def _load_run(self, session: Any, run_id: str) -> dict[str, dict[str, dict[str, Any]]]:
        state: dict[str, dict[str, dict[str, Any]]] = {}
        for coll in sorted(COLLECTIONS - LAZY_COLLECTIONS):
            for row in self._coll(coll).find({"simulation_run_id": run_id}, session=session):
                state.setdefault(coll, {})[row["record_id"]] = row["data"]
        return state

    # -- public API -----------------------------------------------------------

    def find_events(self, run_id: str, *, event_type: Optional[str] = None, account_id: Optional[str] = None,
                    transaction_id: Optional[str] = None, limit: int = 50) -> list[dict[str, Any]]:
        """Audit events from sim_event_log for one run, newest first, whitelisted fields only.
        Uses the (run_id, event_type) and (run_id, transaction_id) indexes."""
        flt: dict[str, Any] = {"run_id": run_id, "event_type": {"$nin": sorted(EVENT_SEARCH_EXCLUDED)}}
        if event_type is not None:
            flt["event_type"] = event_type if event_type not in EVENT_SEARCH_EXCLUDED else {"$in": []}
        if transaction_id is not None:
            flt["transaction_id"] = transaction_id
        if account_id is not None:
            flt["$or"] = [{"sender_id": account_id}, {"receiver_id": account_id}]
        try:
            cur = self._db["sim_event_log"].find(flt, {k: 1 for k in EVENT_SEARCH_FIELDS} | {"_id": 0}) \
                .sort("recorded_at_ns", -1).limit(limit)
            return [_safe_event(d) for d in cur]
        except self._PyMongoError as exc:
            raise self._map_read(exc) from exc

    @contextmanager
    def read(self, run_id: str) -> Iterator[UnitOfWork]:
        from pymongo.read_concern import ReadConcern

        try:
            with self._client.start_session() as session:
                with session.start_transaction(read_concern=ReadConcern("snapshot")):
                    state = self._load_run(session, run_id)  # read-only: commits nothing
                    uow = UnitOfWork(run_id, state, writable=False,
                                     source=_MongoSource(self, session, run_id), lazy=LAZY_COLLECTIONS)
                    try:
                        yield uow
                    except self._PyMongoError as exc:
                        raise self._map_read(exc) from exc
        except self._PyMongoError as exc:
            raise self._map_read(exc) from exc

    def atomic(self, run_id: str, operation: Callable[[UnitOfWork], T]) -> T:
        from pymongo import ReturnDocument
        from pymongo.errors import DuplicateKeyError
        from pymongo.read_concern import ReadConcern
        from pymongo.write_concern import WriteConcern

        # Step 1: create the run's fence document outside the callback. Concurrent
        # first writers can race on the insert; a duplicate key means it exists.
        try:
            self._runs.update_one({"_id": run_id}, {"$setOnInsert": {"version": 0}}, upsert=True)
        except DuplicateKeyError:
            pass
        except self._PyMongoError as exc:
            raise self._map_write(exc) from exc

        def callback(session: Any) -> T:
            # Step 2: bump the version. Concurrent callbacks conflict here and are retried.
            self._runs.find_one_and_update(
                {"_id": run_id}, {"$inc": {"version": 1}},
                session=session, return_document=ReturnDocument.AFTER,
            )
            # Step 3: snapshot the run, run the pure operation on a copy, write the diff.
            before = self._load_run(session, run_id)
            uow = UnitOfWork(run_id, _snapshot(before), writable=True,
                             source=_MongoSource(self, session, run_id), lazy=LAZY_COLLECTIONS)
            result = operation(uow)
            for coll, key in sorted(uow.dirty):
                self._coll(coll).replace_one(
                    {"simulation_run_id": run_id, "record_id": key},
                    {"simulation_run_id": run_id, "record_id": key, "data": uow._state[coll][key]},
                    upsert=True, session=session,
                )
            for coll, key in sorted(uow.deleted):
                self._coll(coll).delete_one({"simulation_run_id": run_id, "record_id": key}, session=session)
            return result

        try:
            with self._client.start_session() as session:
                return session.with_transaction(
                    callback,
                    read_concern=ReadConcern("snapshot"),
                    write_concern=WriteConcern("majority"),
                    max_commit_time_ms=5000,
                )
        except self._PyMongoError as exc:
            raise self._map_write(exc) from exc


    # -- indexes (idempotent) -------------------------------------------------

    def ensure_indexes(self) -> None:
        """Create the indexes from Mongodb.md. Safe to run repeatedly."""
        from pymongo import ASCENDING, DESCENDING

        try:
            for coll in sorted(COLLECTIONS):
                self._db[coll].create_index(
                    [("simulation_run_id", ASCENDING), ("record_id", ASCENDING)], unique=True,
                )
            for coll in ("payment_requests", "transactions"):
                self._db[coll].create_index(
                    [("simulation_run_id", ASCENDING), ("data.transaction_id", ASCENDING)], unique=True,
                )
                self._db[coll].create_index(
                    [("simulation_run_id", ASCENDING), ("data.idempotency_key", ASCENDING)], unique=True,
                )
            self._db["transactions"].create_index(
                [("simulation_run_id", ASCENDING), ("data.sender_id", ASCENDING), ("data.timestamp", DESCENDING)],
            )
            self._db["transactions"].create_index(
                [("simulation_run_id", ASCENDING), ("data.receiver_id", ASCENDING), ("data.timestamp", DESCENDING)],
            )
            self._db["accounts"].create_index([("data.account_status", ASCENDING)])
            self._db["accounts"].create_index([("data.agent_id", ASCENDING)])
            self._db["risk_reports"].create_index([("data.investigation_id", ASCENDING)])
            self._db["investigations"].create_index([("data.risk_report_id", ASCENDING)])
            self._db["audit_events"].create_index([("data.timestamp", ASCENDING)])
        except self._PyMongoError as exc:
            raise ServiceError("DATABASE_UNAVAILABLE", type(exc).__name__) from exc
