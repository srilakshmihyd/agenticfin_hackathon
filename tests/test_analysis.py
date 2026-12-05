import pytest

from agentcircuit.risk_payment.analysis import AnalysisError, run_analysis
from agentcircuit.risk_payment.gateway import AuthorizationError
from agentcircuit.risk_payment.tools.registry import ToolRegistry

from conftest import RUN, balances, open_accounts, pay
from test_investigation import make_cycle_hold


def _run(repo, clock, admin, **kw):
    return run_analysis(repository=repo, run_id=RUN, caller=admin, clock=clock, model="mock", **kw)


def test_analysis_of_an_approved_payment_needs_no_hold(service, repo, admin, clock):
    open_accounts(service, admin, ["a", "b"])
    d = pay(service, clock, "a", "b", 1_000)
    assert d.decision.value == "APPROVED"
    before = balances(repo, ["a", "b"])
    out = _run(repo, clock, admin, target_kind="payment", target_id=d.payment_id, description="looks odd")
    assert out["status"] == "COMPLETE" and out["recommendation"] in ("NO_ACTION", "MAINTAIN_HOLD", "REJECT")
    assert balances(repo, ["a", "b"]) == before
    with repo.read(RUN) as uow:
        assert uow.get("payment_requests", d.payment_id)["status"] == "APPROVED"
        inv = uow.get("investigations", out["investigation_id"])
        assert inv["kind"] == "ADMIN_ANALYSIS" and inv["description"] == "looks odd"


@pytest.mark.parametrize("kind,target", [("account", "a"), ("run", ""), ("question", "")])
def test_account_run_and_question_targets(service, repo, admin, clock, kind, target):
    open_accounts(service, admin, ["a", "b"])
    out = _run(repo, clock, admin, target_kind=kind, target_id=target, description="any mule accounts?")
    assert out["status"] == "COMPLETE" and out["recommendation"] == "NO_ACTION"


def test_analysis_never_changes_a_held_payment(service, repo, admin, clock):
    d = make_cycle_hold(service, admin, clock)
    out = _run(repo, clock, admin, target_kind="payment", target_id=d.payment_id)
    assert out["status"] == "COMPLETE"
    with repo.read(RUN) as uow:
        assert uow.get("payment_requests", d.payment_id)["status"] == "HELD"  # no enforcement


def test_admin_only_and_input_checks(service, repo, admin, reviewer, clock):
    open_accounts(service, admin, ["a"])
    with pytest.raises(AuthorizationError):
        _run(repo, clock, reviewer, target_kind="run")
    for kw in ({"target_kind": "nope"}, {"target_kind": "question"}, {"target_kind": "account"},
               {"target_kind": "account", "target_id": "zzz"}, {"target_kind": "payment", "target_id": "pay-x"},
               {"target_kind": "run", "description": "x" * 2001}):
        with pytest.raises(AnalysisError):
            _run(repo, clock, admin, **kw)


def test_analysis_tools_are_not_offered_to_held_investigations():
    reg = ToolRegistry.load()
    run_wide = {"get_account", "list_recent_payments", "get_run_overview"}
    assert run_wide <= {s.name for s in reg.available("analysis")}
    assert not run_wide & {s.name for s in reg.available("live")}
    assert not run_wide & {s.name for s in reg.available("batch")}
