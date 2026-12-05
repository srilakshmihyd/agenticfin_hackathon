"""Live MongoDB tests. Skipped unless AGENTCIRCUIT_LIVE_MONGODB=1.

They write records, so each test uses its own unique run ID in RISK_MONGODB_DATABASE.
Records for a run are
removed at the end of each test.
"""

from __future__ import annotations

import os
import threading
import uuid
from datetime import datetime, timezone

import pytest

from agentcircuit.contracts import Account, PaymentRequest, Role
from agentcircuit.shared.errors import ServiceError
from agentcircuit.risk_payment.gateway import Caller, RiskPaymentService
from agentcircuit.shared.repository import COLLECTIONS

pytestmark = pytest.mark.skipif(
    os.environ.get("AGENTCIRCUIT_LIVE_MONGODB") != "1",
    reason="set AGENTCIRCUIT_LIVE_MONGODB=1 to run live MongoDB tests",
)


@pytest.fixture(scope="module")
def repo():
    if not os.environ.get("RISK_MONGODB_DATABASE"):
        pytest.skip("RISK_MONGODB_DATABASE is not set")
    from agentcircuit.shared.database import create_repository

    repository = create_repository("mongodb")
    yield repository
    repository._client.close()


@pytest.fixture
def run_id(repo):
    rid = f"livetest-{uuid.uuid4().hex[:12]}"
    yield rid
    for coll in COLLECTIONS:
        repo._db[coll].delete_many({"simulation_run_id": rid})
    repo._db["simulation_runs"].delete_one({"_id": rid})


def _service(repo):
    return RiskPaymentService(repo, clock=lambda: datetime.now(timezone.utc))


def _open(svc, rid, ids, balance=1_000_000):
    admin = Caller("admin", rid, frozenset({Role.ADMIN}))
    for a in ids:
        svc.open_account(Account(run_id=rid, account_id=a, agent_id=f"agent-{a}", currency="USD",
                                 balance_cents=balance), caller=admin)


_FIXED_TIME = datetime(2026, 12, 5, 12, 0, tzinfo=timezone.utc)


def _pay(svc, rid, sender, receiver, amount, key):
    # A fixed requested_at keeps the request fingerprint stable across retries.
    req = PaymentRequest(run_id=rid, idempotency_key=key, sender_account_id=sender, receiver_account_id=receiver,
                         amount_cents=amount, currency="USD", requested_at=_FIXED_TIME)
    return svc.process_transaction(req, caller=Caller(f"agent-{sender}", rid, frozenset({Role.AGENT}),
                                                       frozenset({sender})))


def _balance(repo, rid, acc):
    with repo.read(rid) as uow:
        return uow.get("accounts", acc)["balance_cents"]


def test_indexes_are_created_and_idempotent(repo):
    repo.ensure_indexes()
    repo.ensure_indexes()  # second call must not fail
    keys = {tuple(k for k, _ in i["key"].items()): i.get("unique", False)
            for i in repo._db["transactions"].list_indexes()}
    assert keys[("simulation_run_id", "record_id")]
    assert keys[("simulation_run_id", "data.transaction_id")]
    assert keys[("simulation_run_id", "data.idempotency_key")]
    assert ("simulation_run_id", "data.sender_id", "data.timestamp") in keys
    assert ("simulation_run_id", "data.receiver_id", "data.timestamp") in keys


def test_payment_commits_atomically(repo, run_id):
    svc = _service(repo)
    _open(svc, run_id, ["a", "b"])
    d = _pay(svc, run_id, "a", "b", 10_000, "k1")
    assert (d.decision.value, d.execution.value) == ("APPROVED", "EXECUTED")
    assert _balance(repo, run_id, "a") == 990_000 and _balance(repo, run_id, "b") == 1_010_000
    assert repo._db["transactions"].count_documents({"simulation_run_id": run_id}) == 1


def test_idempotent_replay_does_not_double_debit(repo, run_id):
    svc = _service(repo)
    _open(svc, run_id, ["a", "b"])
    d1 = _pay(svc, run_id, "a", "b", 500, "same")
    d2 = _pay(svc, run_id, "a", "b", 500, "same")
    assert d1 == d2 and _balance(repo, run_id, "a") == 999_500


def test_rollback_leaves_no_partial_state(repo, run_id):
    svc = _service(repo)
    _open(svc, run_id, ["a", "b"])

    def crash(uow):
        acc = uow.get("accounts", "a"); acc["balance_cents"] = 1; uow.put("accounts", "a", acc)
        raise RuntimeError("boom")

    with pytest.raises((RuntimeError, ServiceError)):
        repo.atomic(run_id, crash)
    assert _balance(repo, run_id, "a") == 1_000_000


def test_runs_are_isolated(repo, run_id):
    svc = _service(repo)
    other = f"{run_id}-other"
    try:
        _open(svc, run_id, ["a"])
        _open(svc, other, ["a"], balance=5)
        assert _balance(repo, run_id, "a") == 1_000_000 and _balance(repo, other, "a") == 5
    finally:
        for coll in COLLECTIONS:
            repo._db[coll].delete_many({"simulation_run_id": other})
        repo._db["simulation_runs"].delete_one({"_id": other})


def test_concurrent_payments_serialize_on_run_fence(repo, run_id):
    svc = _service(repo)
    _open(svc, run_id, ["a", "b"], balance=1_000_000)
    results, errors = [], []

    def worker(i):
        try:
            results.append(_pay(svc, run_id, "a", "b", 1_000, f"c{i}"))
        except Exception as exc:  # collected for the assertion below
            errors.append(type(exc).__name__)

    threads = [threading.Thread(target=worker, args=(i,)) for i in range(6)]
    [t.start() for t in threads]
    [t.join() for t in threads]
    assert not errors, errors
    approved = sum(r.decision.value == "APPROVED" for r in results)
    # Money is conserved whatever the risk engine decided for each payment.
    assert _balance(repo, run_id, "a") + _balance(repo, run_id, "b") == 2_000_000
    assert _balance(repo, run_id, "a") == 1_000_000 - 1_000 * approved


def test_unique_idempotency_index_enforced_by_database(repo, run_id):
    from pymongo.errors import DuplicateKeyError

    doc = {"simulation_run_id": run_id, "data": {"transaction_id": "t1", "idempotency_key": "k"}}
    coll = repo._db["payment_requests"]
    coll.insert_one({**doc, "record_id": "r1"})
    with pytest.raises(DuplicateKeyError):
        coll.insert_one({**doc, "record_id": "r2"})


def test_checkpointer_ttl_index(repo):
    """Uses a throwaway database so existing checkpoint indexes are never touched."""
    from agentcircuit.shared.checkpointing import CHECKPOINT_COLLECTION, create_checkpointer

    scratch = f"{repo._db.name}_ckpt_{uuid.uuid4().hex[:8]}"
    try:
        create_checkpointer("mongodb", mongo_client=repo._client, database=scratch)
        ttl = [i for i in repo._client[scratch][CHECKPOINT_COLLECTION].list_indexes() if "expireAfterSeconds" in i]
        assert ttl and ttl[0]["expireAfterSeconds"] == int(os.environ.get("RISK_CHECKPOINT_TTL_SECONDS", 604800))
    finally:
        repo._client.drop_database(scratch)


def test_checkpointer_ttl_conflict_is_a_service_error(repo):
    from agentcircuit.shared.checkpointing import CHECKPOINT_COLLECTION, create_checkpointer

    scratch = f"{repo._db.name}_ckpt_{uuid.uuid4().hex[:8]}"
    try:
        os.environ["RISK_CHECKPOINT_TTL_SECONDS"] = "3600"
        create_checkpointer("mongodb", mongo_client=repo._client, database=scratch)
        os.environ["RISK_CHECKPOINT_TTL_SECONDS"] = "7200"
        with pytest.raises(ServiceError) as exc:
            create_checkpointer("mongodb", mongo_client=repo._client, database=scratch)
        assert exc.value.code == "CHECKPOINTER_UNAVAILABLE"
    finally:
        os.environ.pop("RISK_CHECKPOINT_TTL_SECONDS", None)
        repo._client.drop_database(scratch)


def test_cycle_detected_through_indexed_queries(repo, run_id):
    from datetime import timedelta

    from agentcircuit.shared.repository import build_transaction_filter

    t0 = datetime(2026, 12, 5, 12, 0, tzinfo=timezone.utc)
    now = [t0]
    svc = RiskPaymentService(repo, clock=lambda: now[0])
    _open(svc, run_id, ["a", "b", "c"])

    def pay_at(sender, receiver, key):
        req = PaymentRequest(run_id=run_id, idempotency_key=key, sender_account_id=sender,
                             receiver_account_id=receiver, amount_cents=50_000, currency="USD",
                             requested_at=now[0])
        return svc.process_transaction(req, caller=Caller(f"agent-{sender}", run_id, frozenset({Role.AGENT}),
                                                           frozenset({sender})))

    # Settle b->c, then c->a more than 15 minutes later (so it is not rapid movement).
    assert pay_at("b", "c", "k1").decision.value == "APPROVED"
    now[0] += timedelta(minutes=20)
    assert pay_at("c", "a", "k2").decision.value == "APPROVED"
    now[0] += timedelta(minutes=1)
    # a->b would close the loop a->b->c->a, found by walking indexed neighbour queries.
    d = pay_at("a", "b", "k3")
    assert d.decision.value == "HELD" and "CYCLE_DETECTED" in d.reason_codes
    with repo.read(run_id) as uow:
        assert uow.get("accounts", "a")["balance_cents"] == 1_000_000 + 50_000  # held: no debit

    # Query plan: the sender/time query must use an index, not scan the collection.
    flt = build_transaction_filter(run_id, None, "a", None, "2026-12-01T00:00:00.000000+00:00", None)
    plan = repo._db.command("explain", {"find": "transactions", "filter": flt, "sort": {"data.timestamp": -1}},
                            verbosity="queryPlanner")
    text = str(plan["queryPlanner"]["winningPlan"])
    assert "IXSCAN" in text and "COLLSCAN" not in text, text[:300]
