from datetime import timedelta

import pytest

from agentcircuit.contracts import AccountStatus, PaymentRequest
from agentcircuit.shared.repository import ReadOnlyError
from agentcircuit.risk_payment import ledger
from agentcircuit.risk_payment.gateway import AuthorizationError, Caller, IdempotencyConflict

from conftest import RUN, balances, open_accounts, owner, pay


def test_low_risk_payment_approved_and_executed(service, repo, admin, clock, events):
    open_accounts(service, admin, ["a", "b"])
    d = pay(service, clock, "a", "b", 10_000)
    assert (d.decision.value, d.execution.value) == ("APPROVED", "EXECUTED")
    assert balances(repo, ["a", "b"]) == {"a": 990_000, "b": 1_010_000}
    decision_events = [e for e in events if e["event_type"] == "risk.decision"]
    assert len(decision_events) == 1 and decision_events[0]["terminal"]
    assert decision_events[0]["amount_cents"] == 10_000
    assert {e["event_type"] for e in events} >= {"transaction.received", "ledger.transfer"}


@pytest.mark.parametrize("setup,amount,rule", [
    ({"balance": 100}, 1_000, "POL-001"),
    ({"per_payment_limit_cents": 500}, 1_000, "POL-004"),
    ({"daily_limit_cents": 1_500}, 1_000, "POL-005"),
])
def test_policy_rejections(service, repo, admin, clock, setup, amount, rule):
    open_accounts(service, admin, ["a", "b"], **setup)
    if rule == "POL-005":
        assert pay(service, clock, "a", "b", 1_000).decision.value == "APPROVED"
    d = pay(service, clock, "a", "b", amount)
    assert (d.decision.value, d.execution.value) == ("REJECTED", "NOT_EXECUTED")
    assert d.rule_ids == (rule,)


def test_inactive_and_currency(service, admin, clock):
    open_accounts(service, admin, ["a", "b"])
    open_accounts(service, admin, ["c"], account_status=AccountStatus.RESTRICTED)
    assert pay(service, clock, "a", "c", 100).rule_ids == ("POL-002",)
    assert pay(service, clock, "a", "b", 100, currency="EUR").rule_ids == ("POL-003",)


def test_caller_must_own_sender_and_match_run(service, admin, clock):
    open_accounts(service, admin, ["a", "b"])
    req = PaymentRequest(run_id=RUN, idempotency_key="x", sender_account_id="a", receiver_account_id="b",
                         amount_cents=1, currency="USD", requested_at=clock())
    with pytest.raises(AuthorizationError):
        service.process_transaction(req, caller=owner("b"))
    with pytest.raises(AuthorizationError):
        service.process_transaction(req, caller=Caller("x", "other-run", account_ids=frozenset({"a"})))


def test_idempotency_replays_and_conflicts(service, repo, admin, clock, events):
    open_accounts(service, admin, ["a", "b"])
    d1 = pay(service, clock, "a", "b", 500, key="same")
    d2 = pay(service, clock, "a", "b", 500, key="same")
    assert d1 == d2
    assert balances(repo, ["a"]) == {"a": 999_500}
    assert sum(e["event_type"] == "risk.decision" for e in events) == 1
    with pytest.raises(IdempotencyConflict):
        pay(service, clock, "a", "b", 501, key="same")


def test_idempotency_is_run_scoped(repo, clock, admin):
    from agentcircuit.contracts import Account, Role
    from agentcircuit.risk_payment.gateway import RiskPaymentService
    svc = RiskPaymentService(repo, clock=clock)
    for run in ("r-a", "r-b"):
        adm = Caller("admin", run, frozenset({Role.ADMIN}))
        for acc in ("a", "b"):
            svc.open_account(Account(run_id=run, account_id=acc, agent_id=acc, currency="USD",
                                     balance_cents=1000), caller=adm)
        req = PaymentRequest(run_id=run, idempotency_key="k", sender_account_id="a", receiver_account_id="b",
                             amount_cents=100 if run == "r-a" else 200, currency="USD", requested_at=clock())
        d = svc.process_transaction(req, caller=Caller("a", run, account_ids=frozenset({"a"})))
        assert d.decision.value == "APPROVED"
    with repo.read("r-a") as uow:
        assert uow.get("accounts", "a")["balance_cents"] == 900
    with repo.read("r-b") as uow:
        assert uow.get("accounts", "a")["balance_cents"] == 800


def test_atomic_rollback(repo, service, admin, clock):
    open_accounts(service, admin, ["a", "b"])
    req = PaymentRequest(run_id=RUN, idempotency_key="rb", sender_account_id="a", receiver_account_id="b",
                         amount_cents=100, currency="USD", requested_at=clock())
    def crashes_after_debit(uow):
        ledger.settle(uow, req, payment_id="p-rb", risk_score=0.0, now=clock())
        raise RuntimeError("crash after debit")

    with pytest.raises(RuntimeError):
        repo.atomic(RUN, crashes_after_debit)
    assert balances(repo, ["a", "b"]) == {"a": 1_000_000, "b": 1_000_000}
    with repo.read(RUN) as uow:
        assert uow.get("decisions", "p-rb") is None and uow.find("transactions") == []
        with pytest.raises(ReadOnlyError):
            uow.put("accounts", "a", {})


def test_final_policy_revalidation_in_ledger(repo, service, admin, clock):
    open_accounts(service, admin, ["a", "b"], balance=100)
    req = PaymentRequest(run_id=RUN, idempotency_key="rv", sender_account_id="a", receiver_account_id="b",
                         amount_cents=100, currency="USD", requested_at=clock())
    def drain_then_settle(uow):  # funds drained between gateway check and settlement
        acc = uow.get("accounts", "a"); acc["balance_cents"] = 50; uow.put("accounts", "a", acc)
        return ledger.settle(uow, req, payment_id="p-rv", risk_score=0.0, now=clock())

    d = repo.atomic(RUN, drain_then_settle)
    assert d.decision.value == "REJECTED" and d.rule_ids == ("POL-001",)


def test_cycle_is_held_without_debit(service, repo, admin, clock, events):
    open_accounts(service, admin, ["a", "b", "c"])
    pay(service, clock, "b", "c", 50_000); clock.advance(minutes=20)
    pay(service, clock, "c", "a", 50_000); clock.advance(minutes=20)
    before = balances(repo, ["a", "b", "c"])
    d = pay(service, clock, "a", "b", 50_000)
    assert (d.decision.value, d.execution.value) == ("HELD", "NOT_EXECUTED")
    assert d.investigation_id
    assert balances(repo, ["a", "b", "c"]) == before
    ev = [e for e in events if e["event_type"] == "risk.decision"][-1]
    assert ev["decision"] == "HELD" and not ev["terminal"]
    assert set(ev["data"]["cycle_account_ids"]) == {"a", "b", "c"}
    with repo.read(RUN) as uow:
        assert uow.get("hold_queue", d.payment_id)["status"] == "PENDING"


def test_fan_out_and_velocity_hold(service, admin, clock):
    open_accounts(service, admin, ["s", "r1", "r2", "r3", "r4", "r5"])
    decisions = []
    for r in ["r1", "r2", "r3", "r4", "r5"]:
        decisions.append(pay(service, clock, "s", r, 1_000)); clock.advance(seconds=30)
    assert [d.decision.value for d in decisions[:4]] == ["APPROVED"] * 4
    assert decisions[4].decision.value == "HELD"
    assert {"FAN_OUT", "VELOCITY"} <= set(decisions[4].reason_codes)


def test_incomplete_analysis_holds(repo, admin, clock):
    from agentcircuit.risk_payment.detectors import DetectorConfig
    from agentcircuit.risk_payment.gateway import RiskPaymentService
    svc = RiskPaymentService(repo, clock=clock, detector_cfg=DetectorConfig(max_edges=2))
    open_accounts(svc, admin, ["a", "b", "c"])
    first = pay(svc, clock, "a", "b", 10); clock.advance(minutes=20)
    second = pay(svc, clock, "a", "b", 10); clock.advance(minutes=20)
    assert first.decision.value == second.decision.value == "APPROVED"
    # Two settled edges now use up the 2-edge budget; a third query cannot be completed.
    d = pay(svc, clock, "a", "b", 10)
    assert d.decision.value == "HELD" and "ANALYSIS_INCOMPLETE" in d.reason_codes


def test_repeated_violations_raise_risk(service, admin, clock):
    open_accounts(service, admin, ["a", "b"], balance=100, per_payment_limit_cents=10_000)
    for _ in range(3):
        assert pay(service, clock, "a", "b", 5_000).decision.value == "REJECTED"
    open_accounts(service, admin, ["x"])
    d = pay(service, clock, "a", "x", 50)
    assert "REPEATED_VIOLATIONS" in d.reason_codes


def test_rejected_payment_never_enters_graph(service, repo, admin, clock):
    open_accounts(service, admin, ["a", "b"], balance=10)
    pay(service, clock, "a", "b", 100)
    with repo.read(RUN) as uow:
        assert uow.find("transactions") == []


def test_invariants_over_random_run(service, repo, admin, clock, events):
    import random
    rng = random.Random(1234)
    ids = [f"acc{i}" for i in range(8)]
    open_accounts(service, admin, ids, balance=100_000)
    total = sum(balances(repo, ids).values())
    decided = []
    for _ in range(80):
        s, r = rng.sample(ids, 2)
        decided.append(pay(service, clock, s, r, rng.randint(1, 60_000)))
        clock.advance(seconds=rng.randint(1, 600))
    assert sum(balances(repo, ids).values()) == total  # money is conserved
    terminal = {}
    for e in events:
        if e["terminal"]:
            terminal[e["transaction_id"]] = terminal.get(e["transaction_id"], 0) + 1
    assert all(v == 1 for v in terminal.values())
    held = {d.payment_id for d in decided if d.decision.value == "HELD"}
    assert held.isdisjoint(terminal) and len(terminal) + len(held) == len({d.payment_id for d in decided})
    received = sum(e["event_type"] == "transaction.received" for e in events)
    assert received == len(decided)


def test_transfers_settled_at_the_same_instant_enter_the_graph_in_idempotency_key_order(repo, clock):
    """Edge order decides which cycle a search finds first, so it must not follow the run-dependent id."""
    from datetime import timedelta

    from agentcircuit.contracts import Transfer
    from agentcircuit.risk_payment.graph import load_graph

    def settle_two(uow):
        for transfer_id, key, receiver in (("pay-zzz", "k1", "b"), ("pay-aaa", "k2", "c")):
            uow.put("transactions", transfer_id, Transfer(
                run_id=RUN, transaction_id=transfer_id, idempotency_key=key, sender_id="a", receiver_id=receiver,
                amount_cents=100, currency="USD", timestamp=clock()).model_dump(mode="json"))

    repo.atomic(RUN, settle_two)
    with repo.read(RUN) as uow:
        graph = load_graph(uow, now=clock(), window=timedelta(days=1), max_edges=100)
        assert [e.dst for e in graph.out_edges.get("a")] == ["b", "c"]
