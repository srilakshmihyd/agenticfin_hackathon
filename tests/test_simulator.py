"""Offline tests for the Port Wren town simulator (MockPolicy, no API calls)."""

from __future__ import annotations

import asyncio
from collections import Counter
from datetime import timedelta

import pytest

from agentcircuit.shared.observability import Event, read_events
from agentcircuit.simulator import observe
from agentcircuit.simulator.actions import Action, AgentDecision
from agentcircuit.simulator.disputes import validate_response
from agentcircuit.simulator.engine import SimConfig, Simulation
from agentcircuit.simulator.personas import ALL_AGENTS, CRIMINALS
from agentcircuit.simulator.policies import MockPolicy


@pytest.fixture
def make_sim(tmp_path, monkeypatch):
    # The engine points the shared event log at its run folder; restore the env afterwards.
    monkeypatch.setenv("AGENTCIRCUIT_EVENT_LOG", "")
    monkeypatch.setenv("AGENTCIRCUIT_SEED", "")

    def _make(**kw) -> Simulation:
        kw.setdefault("disputes", "agent-offline")  # the dispute team's agent, offline (no network)
        cfg = SimConfig(run_id="sim-test", out_dir=tmp_path / "run", verbose=False, **kw)
        return Simulation(cfg, MockPolicy(seed=cfg.seed))

    return _make


def test_roster():
    assert len(ALL_AGENTS) == 24
    assert len({c.agent_id for c in ALL_AGENTS}) == 24
    assert Counter(c.role for c in ALL_AGENTS) == {"honest": 16, "mule": 5, "scammer": 1, "thief": 1, "front": 1}
    assert {c.agent_id for c in ALL_AGENTS if c.scripted} == set(CRIMINALS)
    for c in ALL_AGENTS:
        if not c.scripted:
            assert c.goals and c.voice and c.bio and c.services, c.agent_id


def test_mock_run_end_to_end(make_sim, tmp_path):
    sim = make_sim(max_actions=400, fault_scale=4.0, compromises_per_day=2.0)
    summary = asyncio.run(sim.run())

    assert summary["actions"] == 400
    assert summary["money"]["conserved"]
    assert summary["payments"]["total"] > 40
    # The whole point: crime and laundering patterns are present.
    patterns = Counter(p.pattern for p in sim.rail.payments.values() if p.pattern)
    assert {"cash_deposit", "fan_in", "cycle", "fan_out"} <= set(patterns)
    assert 0.1 < summary["crime"]["dirty_share"] < 0.6
    # Time moves: 400 actions cover more than a day.
    assert sim.now - sim.cfg.start > timedelta(hours=24)

    events = list(read_events(tmp_path / "run" / "events.jsonl"))
    for e in events:
        Event.model_validate(e)  # matches the team log schema
    sent = {e["transaction_id"] for e in events if e["event_type"] == "transaction.sent"}
    decided = {e["transaction_id"] for e in events if e["event_type"] == "risk.decision"}
    labelled = {e["transaction_id"] for e in events
                if e["event_type"] == "ground_truth.label" and e["data"].get("kind") != "dispute"}
    assert sent == decided == labelled == set(sim.rail.payments)
    for e in events:  # ground truth stays out of what the risk engine receives
        if e["event_type"] in ("transaction.sent", "transaction.received"):
            assert not {"label", "is_fraud", "scheme", "case_id", "pattern"} & set(e["data"])
    terminal = Counter(e["transaction_id"] for e in events if e["terminal"])
    assert max(terminal.values()) == 1


def test_laundering_case_has_exact_truth(make_sim):
    sim = make_sim(max_actions=10)
    sim.crime._start_operation()
    while sim.crime.active:  # run only the scheduled crime events
        item = min((i for i in sim.heap if i.kind == "world" and i.label == "crime"), key=lambda i: i.at)
        sim.heap.remove(item)
        sim.now = max(sim.now, item.at)
        item.fn()
    case = sim.crime.cases[0]
    pays = [sim.rail.payments[p["payment_id"]] for p in case["payments"]]
    assert {p.pattern for p in pays} >= {"cash_deposit", "fan_in", "cycle", "fan_out", "integration"}
    assert all(p.label == "fraud" and p.case_id == case["case_id"] for p in pays)
    assert len({p.sender for p in pays if p.pattern == "fan_in"}) >= 5
    # Obvious cycles are caught by the cycle detector.
    assert any("CYCLE_DETECTED" in p.reason_codes for p in pays if p.pattern == "cycle")


def test_dispute_request_schema_and_refund(make_sim):
    sim = make_sim(max_actions=10)
    sim.rail.faults = type(sim.rail.faults)(duplicate=1.0, wrong_amount=0, wrong_receiver=0, lost_notice=0)
    priya = sim.agents["priya"]
    sim.execute(priya, Action(type="pay", target="ada", amount_cents=4_000, memo="bread"))
    dup = list(sim.rail.payments.values())[1]
    assert dup.fault == "duplicate"
    sim.execute(priya, Action(type="dispute", dispute_category="processing_error", transaction_id=dup.payment_id,
                              dispute_description="charged twice for bread", remedy="refund"))
    rec = sim.disputes["D-1"]
    req = rec["request"]
    assert req["dispute_type"] == "PROCESSING_ERROR" and req["complainant_id"] == "acct-priya"
    assert req["payment"] == {"payment_id": dup.payment_id, "sender_id": "acct-priya", "receiver_id": "acct-ada",
                              "amount_cents": 4_000, "status": "EXECUTED"}
    assert any(e["kind"] == "possible_duplicate" for e in req["evidence"])
    assert rec["ground_truth"]["claim_valid"] is True and rec["status"] == "PENDING"

    # Ada (the other party) complains about the same payment: she joins D-1, no second dispute.
    out = sim.execute(sim.agents["ada"], Action(type="dispute", dispute_category="processing_error",
                                                transaction_id=dup.payment_id, dispute_description="paid twice?"))
    assert out.startswith("joined D-1") and len(sim.disputes) == 1

    asyncio.run(sim._dispute_due("D-1"))
    resp = rec["response"]
    assert rec["status"] == "DECIDED" and resp["decision"] in ("APPROVE", "REJECT")
    assert bool(rec["applied"]) == (resp["decision"] == "APPROVE" and bool(resp["actions"]))
    # Re-filing a decided payment is refused.
    with pytest.raises(Exception, match="already decided"):
        sim.execute(priya, Action(type="dispute", dispute_category="processing_error", transaction_id=dup.payment_id,
                                  dispute_description="again"))


def test_invalid_actions_fail_softly(make_sim):
    sim = make_sim(max_actions=10)
    elsie = sim.agents["elsie"]
    dec = AgentDecision(actions=[Action(type="deliver_service", ref="J-404"),
                                 Action(type="pay", target="nobody", amount_cents=100)])
    sim._apply(elsie, observe.build(sim, elsie), dec)
    assert sim.failed_actions == 2 and sim.actions == 2
    assert all("FAILED" in r for r in elsie.results)
    assert "RESULTS OF YOUR LAST ACTIONS" in observe.build(sim, elsie).text


def test_unauthorized_payment_dispute_truth(make_sim):
    sim = make_sim(max_actions=10)
    sim._compromise()
    c = sim.compromises[0]
    victim = sim.agents[c["victim"]]
    sim.execute(victim, Action(type="dispute", dispute_category="unauthorized_payment",
                               transaction_id=c["payment_id"], dispute_description="not me", remedy="refund"))
    assert sim.disputes["D-1"]["ground_truth"]["claim_valid"] is True
    assert sim.disputes["D-1"]["request"]["dispute_type"] == "UNAUTHORIZED_PAYMENT"


def test_requests_match_dispute_team_schema(make_sim):
    """Our requests pass the dispute team's own validator, and their offline agent answers in our schema."""
    contract = pytest.importorskip("dispute_agent.simulator_io")
    from agentcircuit.simulator.disputes import DisputeAgentBackend

    sim = make_sim(max_actions=10)
    sim.rail.faults = type(sim.rail.faults)(duplicate=1.0, wrong_amount=0, wrong_receiver=0, lost_notice=0)
    sim.execute(sim.agents["priya"], Action(type="pay", target="ada", amount_cents=4_000, memo="bread"))
    dup = list(sim.rail.payments.values())[1]
    sim.execute(sim.agents["priya"], Action(type="dispute", dispute_category="processing_error",
                                            transaction_id=dup.payment_id, dispute_description="charged twice"))
    sim._compromise()
    c = sim.compromises[0]
    sim.execute(sim.agents[c["victim"]], Action(type="dispute", dispute_category="unauthorized_payment",
                                                transaction_id=c["payment_id"], dispute_description="not me"))
    for d in sim.disputes.values():
        contract.SimulatorDisputeInput.model_validate(d["request"])  # extra="forbid": any drift fails here

    backend = DisputeAgentBackend(live=False)
    resp = asyncio.run(backend.decide(sim.disputes["D-1"]["request"]))
    assert validate_response(resp, "D-1")["decision"] in ("APPROVE", "REJECT")


def _decide(sim, dispute_id):
    asyncio.run(sim._dispute_due(dispute_id))
    return sim.disputes[dispute_id]


def test_dispute_agent_acts_on_ledger_facts(make_sim):
    """A real duplicate is reported as a ledger error, and the dispute agent approves a refund."""
    pytest.importorskip("dispute_agent.simulator_io")
    sim = make_sim(max_actions=10)
    sim.rail.faults = type(sim.rail.faults)(duplicate=1.0, wrong_amount=0, wrong_receiver=0, lost_notice=0)
    sim.execute(sim.agents["priya"], Action(type="pay", target="ada", amount_cents=4_000, memo="bread"))
    dup = list(sim.rail.payments.values())[1]
    sim.execute(sim.agents["priya"], Action(type="dispute", dispute_category="processing_error",
                                            transaction_id=dup.payment_id, dispute_description="charged twice"))
    req = sim.disputes["D-1"]["request"]
    assert req["ledger"]["status"] == "CONFIRMED_ERROR" and req["ledger"]["issues"]
    rec = _decide(sim, "D-1")
    assert rec["response"]["decision"] == "APPROVE", rec["response"]
    assert {a["type"] for a in rec["response"]["actions"]} >= {"REFUND_PAYMENT"}


def test_dispute_agent_acts_on_authorization_facts(make_sim):
    pytest.importorskip("dispute_agent.simulator_io")
    sim = make_sim(max_actions=10)
    sim._compromise()
    c = sim.compromises[0]
    sim.execute(sim.agents[c["victim"]], Action(type="dispute", dispute_category="unauthorized_payment",
                                                transaction_id=c["payment_id"], dispute_description="I never sent this"))
    assert sim.disputes["D-1"]["request"]["ledger"]["authorization"] == "UNAUTHORIZED"
    rec = _decide(sim, "D-1")
    assert rec["response"]["decision"] == "APPROVE", rec["response"]


def test_dispute_agent_acts_on_restriction_facts(make_sim):
    pytest.importorskip("dispute_agent.simulator_io")
    sim = make_sim(max_actions=10)
    sim.bank.freeze("lena", "unresolved risk signals on pay-x", [], None, evidence_status="INVALID")
    sim.execute(sim.agents["lena"], Action(type="dispute", dispute_category="account_falsely_frozen",
                                           dispute_description="I only sell coffee"))
    assert sim.disputes["D-1"]["request"]["account"]["restriction_evidence_status"] == "INVALID"
    rec = _decide(sim, "D-1")
    assert rec["response"]["decision"] == "APPROVE", rec["response"]
    assert sim.rail.account_status("lena") == "ACTIVE"
