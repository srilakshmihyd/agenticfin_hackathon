import json
from datetime import timedelta

import pytest

from agentcircuit.shared.model_provider import MockModelProvider, ModelResponse, ToolCall
from agentcircuit.risk_payment import hold_queue
from agentcircuit.risk_payment.tools.registry import FUNCTIONS, ToolRegistry
from agentcircuit.risk_payment.worker import process_one
from agentcircuit.risk_payment.workflow import Budget, Investigator, create_checkpointer

from conftest import RUN, balances, open_accounts, pay


def make_cycle_hold(service, admin, clock):
    """a->b closes the loop b->c->a and forwards funds a just received:
    two internal patterns (cycle + rapid_movement)."""
    open_accounts(service, admin, ["a", "b", "c"])
    pay(service, clock, "b", "c", 50_000); clock.advance(minutes=20)
    pay(service, clock, "c", "a", 50_000); clock.advance(minutes=1)
    d = pay(service, clock, "a", "b", 50_000)
    assert d.decision.value == "HELD"
    return d


def make_single_pattern_hold(service, admin, clock):
    """Only one internal pattern: a reviewer-flagged relationship."""
    open_accounts(service, admin, ["s", "r1"])
    service.flag_relationship(run_id=RUN, sender="s", receiver="r1", reason="prior case", caller=admin)
    clock.advance(minutes=1)
    d = pay(service, clock, "s", "r1", 1_000)
    assert d.decision.value == "HELD" and d.reason_codes == ("FLAGGED_RELATIONSHIP",)
    return d


def investigator(repo, clock, model=None, budget=Budget(), checkpointer=None, registry=None):
    return Investigator(repository=repo, model=model or MockModelProvider(), registry=registry or ToolRegistry.load(),
                        checkpointer=checkpointer or create_checkpointer("memory"), budget=budget, clock=clock)


def status(repo, payment_id):
    with repo.read(RUN) as uow:
        return uow.get("payment_requests", payment_id)["status"], uow.get("decisions", payment_id)


def test_two_verified_patterns_reject_under_aml002(service, repo, admin, clock, events):
    d = make_cycle_hold(service, admin, clock)
    before = balances(repo, ["a", "b", "c"])
    res = process_one(repository=repo, investigator=investigator(repo, clock), run_id=RUN, worker_id="w1", clock=clock)
    assert res.action == "REJECT" and res.status == "COMPLETE"
    st, dec = status(repo, d.payment_id)
    assert st == "REJECTED" and dec["rule_ids"] == ["AML-002"] and dec["execution"] == "NOT_EXECUTED"
    assert balances(repo, ["a", "b", "c"]) == before  # never debited
    terminal = [e for e in events if e["terminal"] and e["transaction_id"] == d.payment_id]
    assert len(terminal) == 1 and terminal[0]["event_type"] == "risk.resolution"
    enf = [e for e in events if e["event_type"] == "enforcement.decision"][0]
    assert set(enf["data"]["verified_patterns"]) == {"cycle", "rapid_movement"}
    with repo.read(RUN) as uow:
        assert uow.get("flagged_relationships", "a->b")["active"]
        ev = list(uow.find("evidence"))
        assert any(e["source"] == "ML" and e["status"] == "UNVERIFIED" for e in ev)
    for e in events:  # no prompts or reasoning in the audit log
        assert "You are a payment-risk investigator" not in json.dumps(e)


def test_single_pattern_maintains_hold(service, repo, admin, clock):
    d = make_single_pattern_hold(service, admin, clock)
    res = process_one(repository=repo, investigator=investigator(repo, clock), run_id=RUN, worker_id="w1", clock=clock)
    assert res.action == "MAINTAIN_HOLD"
    assert status(repo, d.payment_id)[0] == "HELD"


def _report(findings, rec="REJECT"):
    return ModelResponse(content=json.dumps({"summary": "s", "findings": findings, "recommendation": rec}))


def test_model_recommendation_alone_cannot_reject(service, repo, admin, clock):
    d = make_cycle_hold(service, admin, clock)
    fake = [{"pattern": "cycle", "evidence_ids": ["ev-made-up"], "policy_ids": ["AML-002"]},
            {"pattern": "fan_in", "evidence_ids": ["ev-also-fake"], "policy_ids": ["NOT-A-POLICY"]}]
    model = MockModelProvider(script=[_report(fake), _report(fake)])
    res = process_one(repository=repo, investigator=investigator(repo, clock, model), run_id=RUN,
                      worker_id="w1", clock=clock)
    assert res.action == "MAINTAIN_HOLD" and res.status == "INCOMPLETE"
    assert model.calls == 2  # one bounded correction, then stop
    assert status(repo, d.payment_id)[0] == "HELD"


def test_ml_evidence_never_counts_for_enforcement(service, repo, admin, clock):
    d = make_single_pattern_hold(service, admin, clock)
    script = [
        ModelResponse(content=None, tool_calls=(
            ToolCall("c1", "run_detectors", {"payment_id": d.payment_id}),
            ToolCall("c2", "ml_fraud_score", {"account_id": "s"}),
            ToolCall("c3", "ml_similar_accounts", {"account_id": "s", "k": 3}),
        )),
    ]
    model = MockModelProvider(script=script)
    inv = investigator(repo, clock, model)
    # Second turn: cite the fan_out evidence plus ML evidence relabelled as a pattern.
    orig = model.complete

    def complete(messages, tools, *, timeout_s):
        if model.script:
            return orig(messages, tools, timeout_s=timeout_s)
        ids = {}
        for m in messages:
            if m.get("role") == "tool":
                for ev in json.loads(m["content"]).get("evidence", []):
                    ids[ev["tool"]] = ev["evidence_id"]
        return _report([
            {"pattern": "flagged_relationship", "evidence_ids": [ids["run_detectors"]], "policy_ids": ["AML-001"]},
            {"pattern": "ml_high_risk", "evidence_ids": [ids["ml_fraud_score"]], "policy_ids": ["AML-001"]},
            {"pattern": "similar_to_mule", "evidence_ids": [ids["ml_similar_accounts"]], "policy_ids": ["AML-001"]},
        ])

    model.complete = complete
    res = process_one(repository=repo, investigator=inv, run_id=RUN, worker_id="w1", clock=clock)
    assert res.status == "COMPLETE" and res.action == "MAINTAIN_HOLD"
    assert status(repo, d.payment_id)[0] == "HELD"


def test_budget_exhaustion_keeps_hold(service, repo, admin, clock):
    d = make_cycle_hold(service, admin, clock)
    res = process_one(repository=repo, investigator=investigator(repo, clock, budget=Budget(max_model_calls=1)),
                      run_id=RUN, worker_id="w1", clock=clock)
    assert res.status == "INCOMPLETE" and res.action == "MAINTAIN_HOLD"
    assert status(repo, d.payment_id)[0] == "HELD"


def test_lost_lease_cannot_finalize_and_replay_does_not_repeat_calls(service, repo, admin, clock, events):
    d = make_cycle_hold(service, admin, clock)
    model = MockModelProvider()
    cp = create_checkpointer("memory")
    inv = investigator(repo, clock, model, checkpointer=cp)

    real_run = inv.run

    def slow_run(**kw):  # the investigation outlives the 1-minute lease
        out = real_run(**kw)
        clock.advance(minutes=2)
        return out

    inv.run = slow_run
    r1 = process_one(repository=repo, investigator=inv, run_id=RUN, worker_id="w1", clock=clock,
                     lease_for=timedelta(minutes=1))
    assert r1.lease_lost
    assert status(repo, d.payment_id)[0] == "HELD"
    with repo.read(RUN) as uow:
        assert uow.get("investigations", d.investigation_id)["status"] == "OPEN"
    calls_after_first = model.calls

    inv.run = real_run
    r2 = process_one(repository=repo, investigator=inv, run_id=RUN, worker_id="w2", clock=clock)
    assert r2.replay and r2.attempt == 2 and r2.action == "REJECT"
    assert model.calls == calls_after_first  # resumed from checkpoint, no repeated model calls
    assert status(repo, d.payment_id)[0] == "REJECTED"
    with repo.read(RUN) as uow:
        assert uow.get("hold_queue", d.payment_id)["status"] == "DONE"


def test_resume_after_crash_does_not_repeat_completed_calls(service, repo, admin, clock):
    d = make_cycle_hold(service, admin, clock)
    counts = {"run_detectors": 0}

    def counting_detectors(ctx, **kw):
        counts["run_detectors"] += 1
        return FUNCTIONS["run_detectors"](ctx, **kw)

    registry = ToolRegistry.load(functions={**FUNCTIONS, "run_detectors": counting_detectors})

    class Crashy(MockModelProvider):
        crash = True

        def complete(self, messages, tools, *, timeout_s):
            if any(m.get("role") == "tool" for m in messages) and self.crash:
                raise RuntimeError("process died")
            return super().complete(messages, tools, timeout_s=timeout_s)

    model = Crashy()
    cp = create_checkpointer("memory")
    inv = investigator(repo, clock, model, checkpointer=cp, registry=registry)
    with pytest.raises(RuntimeError):
        process_one(repository=repo, investigator=inv, run_id=RUN, worker_id="w1", clock=clock,
                    lease_for=timedelta(minutes=1))
    assert counts["run_detectors"] == 1
    first_calls = model.calls
    model.crash = False
    clock.advance(minutes=2)  # lease expires -> another worker replays
    res = process_one(repository=repo, investigator=inv, run_id=RUN, worker_id="w2", clock=clock)
    assert res.replay and res.action == "REJECT"
    assert counts["run_detectors"] == 1  # tool not re-run
    assert model.calls == first_calls + 1  # only the crashed model call is redone


def test_tools_node_audit_has_attempt(service, repo, admin, clock, events):
    make_cycle_hold(service, admin, clock)
    process_one(repository=repo, investigator=investigator(repo, clock), run_id=RUN, worker_id="w1", clock=clock)
    nodes = [e for e in events if e["event_type"] in ("investigation.node", "investigation.tool")]
    assert nodes and all(e["attempt"] == 1 for e in nodes)


def test_claim_returns_none_when_queue_empty(repo, clock):
    assert hold_queue.claim(repo, run_id=RUN, worker_id="w", now=clock(), lease_for=timedelta(minutes=1)) is None


def test_holds_placed_at_the_same_instant_are_claimed_in_idempotency_key_order_not_payment_id_order(repo, clock):
    """A payment id is a hash of the run id. Breaking the tie on it made a seeded run depend on its run id."""
    def hold_two(uow):
        for payment_id, key in (("pay-zzz", "k1"), ("pay-aaa", "k2")):
            hold_queue.enqueue(uow, run_id=RUN, payment_id=payment_id, investigation_id="inv-" + payment_id[4:],
                               now=clock(), idempotency_key=key)

    repo.atomic(RUN, hold_two)
    claimed = [hold_queue.claim(repo, run_id=RUN, worker_id="w", now=clock(), lease_for=timedelta(minutes=1))
               for _ in range(3)]
    assert [lease and lease.payment_id for lease in claimed] == ["pay-zzz", "pay-aaa", None]


def test_prompt_lists_policy_catalog_and_pattern_rule():
    from agentcircuit.risk_payment.policy import POLICY_CATALOG
    from agentcircuit.risk_payment.workflow import SYSTEM_PROMPT

    for pid in POLICY_CATALOG:
        assert pid in SYSTEM_PROMPT
    assert "NOT policy IDs" in SYSTEM_PROMPT
    assert "exact `pattern` value" in SYSTEM_PROMPT


def test_fenced_json_report_is_accepted_but_unknown_policy_is_not():
    from agentcircuit.risk_payment.reports import validate_report

    body = {"summary": "s", "findings": [], "recommendation": "MAINTAIN_HOLD"}
    assert validate_report("```json\n" + json.dumps(body) + "\n```", {}).passed
    assert validate_report("```\n" + json.dumps(body) + "\n```", {}).passed
    assert not validate_report("note: " + json.dumps(body), {}).passed
    bad = {"summary": "s", "recommendation": "MAINTAIN_HOLD", "findings": [
        {"pattern": "cycle", "evidence_ids": ["x"], "policy_ids": ["FLAGGED_RELATIONSHIP"]}]}
    errors = validate_report(json.dumps(bad), {}).errors
    assert any("unknown policy: FLAGGED_RELATIONSHIP" in e for e in errors)


def test_correction_message_lists_valid_policy_ids(service, repo, admin, clock):
    from agentcircuit.risk_payment.policy import POLICY_CATALOG

    d = make_single_pattern_hold(service, admin, clock)
    bad = json.dumps({"summary": "s", "recommendation": "MAINTAIN_HOLD", "findings": [
        {"pattern": "p", "evidence_ids": ["nope"], "policy_ids": ["NOPE"]}]})
    seen = []

    class Recording(MockModelProvider):
        def complete(self, messages, tools, *, timeout_s):
            seen.append(list(messages))
            return super().complete(messages, tools, timeout_s=timeout_s)

    model = Recording(script=[ModelResponse(content=bad), ModelResponse(content=bad)])
    result = process_one(repository=repo, investigator=investigator(repo, clock, model=model),
                         run_id=RUN, worker_id="w1", clock=clock)
    assert result.action == "MAINTAIN_HOLD" and result.status == "INCOMPLETE"
    assert status(repo, d.payment_id)[0] == "HELD"
    correction = json.loads(seen[1][-1]["content"])
    assert correction["valid_policy_ids"] == sorted(POLICY_CATALOG)
    assert correction["issued_evidence_ids"] == []


def test_langgraph_receives_user_description_as_unverified_context(service, repo, admin, clock):
    d = make_single_pattern_hold(service, admin, clock)
    seen = []

    class Recording(MockModelProvider):
        def complete(self, messages, tools, *, timeout_s):
            seen.append(json.loads(messages[1]["content"]))
            return super().complete(messages, tools, timeout_s=timeout_s)

    inv = Investigator(
        repository=repo, model=Recording(), registry=ToolRegistry.load(),
        checkpointer=create_checkpointer("memory"), clock=clock,
        user_description="Customer disputes the risk flag",
    )
    process_one(repository=repo, investigator=inv, run_id=RUN, worker_id="w1", clock=clock)
    assert seen[0]["user_description"] == "Customer disputes the risk flag"
    assert seen[0]["user_description_trust"].startswith("UNVERIFIED")
