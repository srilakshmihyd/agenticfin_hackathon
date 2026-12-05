import os
from datetime import timedelta

import pytest

from agentcircuit.contracts import AccountStatus
from agentcircuit.shared.database import create_repository
from agentcircuit.shared.model_provider import ModelError, create_model_provider
from agentcircuit.shared.repository import MongoRepository, RepositoryError
from agentcircuit.risk_payment.gateway import AuthorizationError, ReviewError
from agentcircuit.risk_payment.tools.registry import ToolContext, ToolError, ToolRegistry

from conftest import RUN, balances, open_accounts, owner, pay
from test_investigation import make_cycle_hold


# ------------------------------------------------------------------ review


def test_reviewer_reject_and_maintain(service, repo, admin, reviewer, clock, events):
    d = make_cycle_hold(service, admin, clock)
    kept = service.review_held_payment(run_id=RUN, payment_id=d.payment_id, action="MAINTAIN_HOLD",
                                       reason="need more info", caller=reviewer)
    assert kept.decision.value == "HELD"
    rej = service.review_held_payment(run_id=RUN, payment_id=d.payment_id, action="REJECT",
                                      reason="confirmed loop", caller=reviewer)
    assert (rej.decision.value, rej.execution.value) == ("REJECTED", "NOT_EXECUTED")
    terminal = [e for e in events if e["terminal"] and e["transaction_id"] == d.payment_id]
    assert len(terminal) == 1
    with pytest.raises(ReviewError):
        service.review_held_payment(run_id=RUN, payment_id=d.payment_id, action="REJECT", reason="x", caller=reviewer)


@pytest.mark.parametrize("action", ["APPROVE", "RELEASE", "release"])
def test_no_release_action_exists(service, admin, reviewer, clock, action):
    d = make_cycle_hold(service, admin, clock)
    with pytest.raises(ReviewError):
        service.review_held_payment(run_id=RUN, payment_id=d.payment_id, action=action, reason="x", caller=reviewer)


def test_agents_cannot_review(service, admin, clock):
    d = make_cycle_hold(service, admin, clock)
    with pytest.raises(AuthorizationError):
        service.review_held_payment(run_id=RUN, payment_id=d.payment_id, action="REJECT", reason="x",
                                    caller=owner("a"))


def test_restriction_and_recovery(service, repo, admin, reviewer, clock):
    d = make_cycle_hold(service, admin, clock)
    with pytest.raises(AuthorizationError):
        service.restrict_account(run_id=RUN, account_id="a", reason="x", evidence_ids=[], caller=owner("a"))
    r1 = service.restrict_account(run_id=RUN, account_id="a", reason="loop", evidence_ids=[], caller=reviewer)
    assert pay(service, clock, "a", "c", 10).rule_ids == ("POL-002",)

    with pytest.raises(ReviewError):  # no attestation
        service.recover_account(run_id=RUN, account_id="a", evidence_ids=[], caller=reviewer)
    stale = service.attest_restriction(run_id=RUN, restriction_id=r1, summary="ok", caller=reviewer)
    service.recover_account(run_id=RUN, account_id="a", evidence_ids=[stale], caller=reviewer)

    r2 = service.restrict_account(run_id=RUN, account_id="a", reason="again", evidence_ids=[], caller=reviewer)
    with pytest.raises(ReviewError):  # evidence for an old restriction does not count
        service.recover_account(run_id=RUN, account_id="a", evidence_ids=[stale], caller=reviewer)
    fresh = service.attest_restriction(run_id=RUN, restriction_id=r2, summary="ok", caller=reviewer)
    service.recover_account(run_id=RUN, account_id="a", evidence_ids=[fresh], caller=reviewer)

    with repo.read(RUN) as uow:
        assert uow.get("accounts", "a")["account_status"] == AccountStatus.ACTIVE.value
        assert uow.get("payment_requests", d.payment_id)["status"] == "HELD"  # recovery never releases


def test_recover_missing_account_is_a_review_error(service, reviewer):
    with pytest.raises(ReviewError, match="account not found"):
        service.recover_account(run_id=RUN, account_id="ghost", evidence_ids=[], caller=reviewer)


def test_dispute_handoff_payload(service, admin, clock):
    d = make_cycle_hold(service, admin, clock)
    payload = service.dispute_handoff(run_id=RUN, payment_id=d.payment_id, complainant_id="agent-a",
                                      complaint="held incorrectly", uploaded_evidence=[], caller=owner("a"))
    assert set(payload) == {"trace_id", "parent_span_id", "transaction_id", "complainant_id", "complaint",
                            "risk_report", "transaction", "uploaded_evidence"}
    assert payload["transaction"]["amount"] == 50_000 and payload["risk_report"]["decision"] == "HELD"
    with pytest.raises(AuthorizationError):
        service.dispute_handoff(run_id=RUN, payment_id=d.payment_id, complainant_id="x", complaint="x",
                                uploaded_evidence=[], caller=owner("zzz"))


# ------------------------------------------------------------------- tools


def _ctx(repo, clock, payment_id="p1"):
    return ToolContext(repository=repo, run_id=RUN, investigation_id="inv-1", payment_id=payment_id, now=clock())


def test_registry_config_and_validation(repo, clock):
    reg = ToolRegistry.load()
    live = {s.name for s in reg.available("live")}
    batch = {s.name for s in reg.available("batch")}
    assert "ml_fraud_score" not in live and "ml_fraud_score" in batch
    assert "public_name_lookup" not in batch  # disabled in tools.toml
    ctx = _ctx(repo, clock)
    with pytest.raises(ToolError):
        reg.call(ctx, "ml_fraud_score", {"account_id": "a"}, mode="live")
    with pytest.raises(ToolError):
        reg.call(ctx, "public_name_lookup", {"name": "Acme"}, mode="batch")
    with pytest.raises(ToolError):
        reg.call(ctx, "get_policy", {"policy_id": "AML-001", "extra": 1}, mode="live")
    with pytest.raises(ToolError):
        reg.call(ctx, "get_account_activity", {"account_id": "a", "limit": 500}, mode="live")
    with pytest.raises(ToolError):
        reg.call(ctx, "__import__", {}, mode="batch")
    assert reg.call(ctx, "get_policy", {"policy_id": "AML-002"}, mode="live")["result"]["policy_id"] == "AML-002"


def test_tools_are_scoped_to_their_payment(service, repo, admin, clock):
    d = make_cycle_hold(service, admin, clock)
    reg = ToolRegistry.load()
    with pytest.raises(ToolError):
        reg.call(_ctx(repo, clock, payment_id="other"), "get_payment", {"payment_id": d.payment_id}, mode="live")
    out = reg.call(_ctx(repo, clock, payment_id=d.payment_id), "get_payment", {"payment_id": d.payment_id}, mode="live")
    assert out["result"]["status"] == "HELD"


def test_unregistered_function_is_unavailable(tmp_path):
    toml = tmp_path / "t.toml"
    toml.write_text('[tools.os_system]\nenabled = true\nmode = "live"\ndescription = "x"\nparams = {}\n')
    assert ToolRegistry.load(toml).available("batch") == []


# --------------------------------------------------------- infrastructure


def test_no_database_fallback(monkeypatch):
    from agentcircuit.shared.errors import ServiceError

    monkeypatch.delenv("RISK_MONGODB_URI", raising=False)
    with pytest.raises(ServiceError) as exc:
        create_repository("mongodb")
    assert exc.value.code == "MONGODB_NOT_CONFIGURED"
    with pytest.raises(RepositoryError):
        create_repository("sqlite")


def test_mongo_refuses_standalone():
    from agentcircuit.shared.database import check_topology
    from agentcircuit.shared.errors import ServiceError

    class Admin:
        def command(self, name):
            return {"isWritablePrimary": True}  # standalone: no setName, not mongos

    class Client:
        admin = Admin()

    with pytest.raises(ServiceError) as exc:
        check_topology(Client())
    assert exc.value.code == "MONGODB_TRANSACTIONS_REQUIRED"

    class ReplicaAdmin:
        def command(self, name):
            return {"setName": "rs0"}

    class ReplicaClient:
        admin = ReplicaAdmin()

    check_topology(ReplicaClient())  # replica set passes


def test_model_provider_is_explicit(monkeypatch):
    monkeypatch.delenv("AGENTCIRCUIT_MODEL", raising=False)
    with pytest.raises(ModelError):
        create_model_provider()
    assert create_model_provider("mock").name == "mock"
    assert create_model_provider("litellm:deepseek/deepseek-chat").name.startswith("litellm:")


def test_sandbox_is_opt_in_and_fails_closed(monkeypatch, repo, clock, tmp_path):
    from agentcircuit.integrations import sandbox

    reg = ToolRegistry.load()
    monkeypatch.delenv("RISK_SANDBOX_ENABLED", raising=False)
    with pytest.raises(sandbox.SandboxDisabled):
        sandbox.run_code("1", registry=reg, ctx=_ctx(repo, clock))
    monkeypatch.setenv("RISK_SANDBOX_ENABLED", "true")
    monkeypatch.setenv("RISK_SANDBOX_PROVIDER", "python")
    with pytest.raises(sandbox.SandboxDisabled):
        sandbox.run_code("1", registry=reg, ctx=_ctx(repo, clock))
    monkeypatch.setenv("RISK_SANDBOX_PROVIDER", "deno")
    monkeypatch.setenv("DENO_DIR", str(tmp_path))
    monkeypatch.setenv("PYODIDE_DIR", str(tmp_path / "missing"))
    with pytest.raises(sandbox.SandboxUnavailable):
        sandbox.run_code("1", registry=reg, ctx=_ctx(repo, clock))


def test_sandbox_live_bridge(monkeypatch, repo, clock):
    from agentcircuit.integrations import sandbox

    if sandbox.find_pyodide() is None:
        pytest.skip("pyodide assets not available")
    monkeypatch.setenv("RISK_SANDBOX_ENABLED", "true")
    monkeypatch.setenv("RISK_SANDBOX_PROVIDER", "deno")
    code = """
p = await call_tool('get_policy', policy_id='REC-001')
blocked = []
try:
    import js
    await js.fetch('https://example.com')
except Exception as e:
    blocked.append('net')
try:
    await call_tool('ml_fraud_score', nope=1)
except Exception:
    blocked.append('schema')
{'policy': p['result']['policy_id'], 'blocked': blocked}
"""
    res = sandbox.run_code(code, registry=ToolRegistry.load(), ctx=_ctx(repo, clock), timeout_s=90)
    assert res.result == {"policy": "REC-001", "blocked": ["net", "schema"]}


def test_nimble_scope_and_unavailable_integrations(monkeypatch):
    from agentcircuit.integrations import nimble

    with pytest.raises(ToolError):
        nimble.lookup_public_name("http://evil.example/?x=1")
    monkeypatch.delenv("RISK_NIMBLE_API_URL", raising=False)
    with pytest.raises(ToolError):
        nimble.lookup_public_name("Acme Corp")
    with pytest.raises(nimble.IntegrationUnavailable):
        nimble.monk_lookup()
    with pytest.raises(nimble.IntegrationUnavailable):
        nimble.cognee_lookup()


def test_ml_is_advisory():
    from agentcircuit_ml import advisory

    edges = [{"src": "a", "dst": "b", "amount_cents": 100, "ts": 0}, {"src": "b", "dst": "a", "amount_cents": 90, "ts": 1}]
    s = advisory.fraud_scores(edges, ["a", "b", "c"], "a")
    assert s["status"] == "UNVERIFIED" and set(s["scores"]) == {"random_forest", "mlp", "gnn"}
    sim = advisory.similar_accounts(edges, ["a", "b", "c"], "a", k=2)
    assert sim["search"] == "exact_cosine" and len(sim["neighbours"]) == 2
