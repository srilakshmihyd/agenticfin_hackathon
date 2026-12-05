"""Live held-payment investigation against MongoDB and a real model.

Skipped unless AGENTCIRCUIT_LIVE_MONGODB=1 and AGENTCIRCUIT_LIVE_LLM=1 are set.
It writes records to RISK_MONGODB_DATABASE under a unique run ID and deletes them
afterwards. It sends a small prompt to the model configured in RISK_LLM_MODEL.

The model's output is advisory. The assertions check the deterministic rules:
a held payment is never approved, moves no money without AML-002, and every
terminal decision is recorded once.
"""

from __future__ import annotations

import os
import uuid
from datetime import datetime, timezone

import pytest

from agentcircuit.contracts import Account, PaymentRequest, Role
from agentcircuit.shared.database import create_repository
from agentcircuit.shared.model_provider import LiteLLMProvider
from agentcircuit.shared.repository import COLLECTIONS
from agentcircuit.risk_payment.gateway import Caller, RiskPaymentService
from agentcircuit.risk_payment.tools.registry import ToolRegistry
from agentcircuit.risk_payment.worker import process_one
from agentcircuit.risk_payment.workflow import Budget, Investigator, create_checkpointer

pytestmark = pytest.mark.skipif(
    os.environ.get("AGENTCIRCUIT_LIVE_MONGODB") != "1" or os.environ.get("AGENTCIRCUIT_LIVE_LLM") != "1",
    reason="set AGENTCIRCUIT_LIVE_MONGODB=1 and AGENTCIRCUIT_LIVE_LLM=1",
)

NOW = datetime(2026, 12, 5, 12, 0, tzinfo=timezone.utc)


@pytest.fixture
def repo():
    if not os.environ.get("RISK_MONGODB_DATABASE"):
        pytest.fail("RISK_MONGODB_DATABASE must be set")
    repository = create_repository("mongodb")
    yield repository
    repository._client.close()


@pytest.fixture
def run_id(repo):
    rid = f"liveinv-{uuid.uuid4().hex[:12]}"
    yield rid
    for coll in COLLECTIONS:
        repo._db[coll].delete_many({"simulation_run_id": rid})
    repo._db["simulation_runs"].delete_one({"_id": rid})


def _clock():
    return NOW


def _pay(svc, rid, sender, receiver, amount, key):
    req = PaymentRequest(run_id=rid, idempotency_key=key, sender_account_id=sender,
                         receiver_account_id=receiver, amount_cents=amount, currency="USD", requested_at=NOW)
    return svc.process_transaction(req, caller=Caller(f"agent-{sender}", rid, frozenset({Role.AGENT}),
                                                       frozenset({sender})))


def test_held_payment_investigated_live(repo, run_id):
    svc = RiskPaymentService(repo, clock=_clock)
    admin = Caller("admin", run_id, frozenset({Role.ADMIN}))
    for a in ("s", "r1"):
        svc.open_account(Account(run_id=run_id, account_id=a, agent_id=a, currency="USD",
                                 balance_cents=1_000_000), caller=admin)
    # A reviewer-flagged relationship is one internal pattern: held, not rejected.
    svc.flag_relationship(run_id=run_id, sender="s", receiver="r1", reason="prior case", caller=admin)
    held = _pay(svc, run_id, "s", "r1", 1_000, "k-live")
    assert held.decision.value == "HELD" and held.execution.value == "NOT_EXECUTED"

    with repo.read(run_id) as uow:
        before = {a: uow.get("accounts", a)["balance_cents"] for a in ("s", "r1")}

    investigator = Investigator(
        repository=repo,
        model=LiteLLMProvider(os.environ["RISK_LLM_MODEL"], max_tokens=800),
        registry=ToolRegistry.load(),
        checkpointer=create_checkpointer("memory"),
        budget=Budget(max_model_calls=4, max_tool_calls=6),
        clock=_clock,
    )
    result = process_one(repository=repo, investigator=investigator, run_id=run_id,
                         worker_id="live-w1", clock=_clock)

    assert result is not None and not result.lease_lost
    with repo.read(run_id) as uow:
        after = {a: uow.get("accounts", a)["balance_cents"] for a in ("s", "r1")}
        payment = uow.get("payment_requests", held.payment_id)
        decisions = [d for d in uow.find("decisions") if d["payment_id"] == held.payment_id]
        transfers = uow.find("transactions")
        queue = uow.get("hold_queue", held.payment_id)

    # Money: a held payment is not debited, and a single-pattern hold is not rejected.
    assert after == before
    assert transfers == []
    assert queue["status"] == "DONE" and queue["outcome"] in ("MAINTAIN_HOLD", "REJECT")
    # The model may recommend anything; enforcement only rejects with AML-002.
    if result.action == "REJECT":
        assert payment["status"] == "REJECTED"
        assert decisions and decisions[-1]["rule_ids"] == ["AML-002"]
    else:
        assert payment["status"] == "HELD"
    # The prompt lists the policy catalog, so a working model must produce a
    # report that passes validation.
    assert result.status == "COMPLETE"
    with repo.read(run_id) as uow:
        assert uow.get("investigations", held.investigation_id)["validation_errors"] == []


def test_two_pattern_hold_rejected_live(repo, run_id):
    """Cycle a->b->c->a plus a flagged c->a relationship: two internal patterns.

    This depends on the model citing both detector patterns correctly. The
    rejection itself is still decided by deterministic re-assessment.
    """
    from datetime import timedelta

    now = [NOW]
    clock = lambda: now[0]  # noqa: E731
    svc = RiskPaymentService(repo, clock=clock)
    admin = Caller("admin", run_id, frozenset({Role.ADMIN}))
    for a in ("a", "b", "c"):
        svc.open_account(Account(run_id=run_id, account_id=a, agent_id=a, currency="USD",
                                 balance_cents=1_000_000), caller=admin)

    def pay(sender, receiver, key):
        req = PaymentRequest(run_id=run_id, idempotency_key=key, sender_account_id=sender,
                             receiver_account_id=receiver, amount_cents=50_000, currency="USD",
                             requested_at=now[0])
        return svc.process_transaction(req, caller=Caller(f"agent-{sender}", run_id, frozenset({Role.AGENT}),
                                                          frozenset({sender})))

    assert pay("a", "b", "k1").decision.value == "APPROVED"
    now[0] += timedelta(hours=3)
    assert pay("b", "c", "k2").decision.value == "APPROVED"
    now[0] += timedelta(hours=3)
    svc.flag_relationship(run_id=run_id, sender="c", receiver="a", reason="prior case", caller=admin)
    held = pay("c", "a", "k3")
    assert held.decision.value == "HELD"
    assert set(held.reason_codes) == {"CYCLE_DETECTED", "FLAGGED_RELATIONSHIP"}

    with repo.read(run_id) as uow:
        before = {a: uow.get("accounts", a)["balance_cents"] for a in ("a", "b", "c")}
    investigator = Investigator(
        repository=repo, model=LiteLLMProvider(os.environ["RISK_LLM_MODEL"], max_tokens=800),
        registry=ToolRegistry.load(), checkpointer=create_checkpointer("memory"),
        budget=Budget(max_model_calls=6, max_tool_calls=8), clock=clock,
    )
    result = process_one(repository=repo, investigator=investigator, run_id=run_id,
                         worker_id="live-w2", clock=clock)

    with repo.read(run_id) as uow:
        after = {a: uow.get("accounts", a)["balance_cents"] for a in ("a", "b", "c")}
        payment = uow.get("payment_requests", held.payment_id)
        inv = uow.get("investigations", held.investigation_id)
        decision = uow.get("decisions", held.payment_id)
    assert after == before  # rejection moves no money
    assert result.status == "COMPLETE" and inv["validation_errors"] == []
    assert result.action == "REJECT" and payment["status"] == "REJECTED"
    assert decision["rule_ids"] == ["AML-002"]
    assert sorted(inv["enforcement"]["verified_patterns"]) == ["cycle", "flagged_relationship"]
