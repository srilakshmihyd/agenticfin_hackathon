"""What each agent did and what passed between them, from hand-built rows in the team's shape."""

from helpers import ev

from obs import agents, configure, emit, invariants, metrics
from obs.events import read_events
from obs.from_teamlog import convert, new_state

NS = 1_000_000_000


def row(seq, what, decision, tx=None, at=0, component="risk_payment", **kw):
    return {"seq": seq, "pid": 7, "recorded_at_ns": at * NS, "event_type": what, "decision": decision,
            "trace_id": f"tr-{tx or kw.get('dispute_id')}", "span_id": f"s{seq}", "parent_span_id": None,
            "component": component, "transaction_id": tx, "reason_code": "OK", "reason": "", "rule_id": None,
            "attempt": None, "agent_ids": [], "data": {}, **kw}


def payment(seq, tx, cents, decision, at, label="legit", scheme=None, by="owner", signals=()):
    who = {"sender_id": f"acct-{tx}-from", "receiver_id": f"acct-{tx}-to", "amount_cents": cents}
    truth = {"label": label, "is_fraud": label == "fraud", "scheme": scheme, "initiated_by": by}
    return [
        row(seq, "transaction.sent", "SENT", tx, at, "simulator", **who),
        row(seq + 1, "transaction.received", "RECEIVED", tx, at, **who),
        row(seq + 2, "risk.decision", decision, tx, at, rule_id=None if decision == "APPROVED" else "AML-001",
            reason_code="LOW_RISK" if decision == "APPROVED" else "RISK_HOLD",
            data={"signals": [{"detector": s} for s in signals]}, **who),
        row(seq + 3, "ground_truth.label", "LABEL", tx, at, "simulator", data=truth, **who),
    ]


def run_events(tmp_path):
    """p1: a customer's payment, approved. p2: an account takeover, approved; its victim disputes and is
    refunded, and the refund (p5) is held. p3: a customer's payment held on a cycle, investigated and
    rejected. p4: layering, held on two signals. D-2: a false claim, denied. One account is restricted."""
    rows = (payment(1, "p1", 1000, "APPROVED", 1)
            + payment(5, "p2", 25000, "APPROVED", 2, "fraud", "unauthorized_payment", "attacker")
            + payment(9, "p3", 4000, "HELD", 3, signals=("cycle",))
            + payment(13, "p4", 3000, "HELD", 4, "fraud", "layering", signals=("cycle", "rapid_movement")))
    rows += [
        row(17, "investigation.node", "COMPLETED", "p3", 5, "risk_investigator", data={"node": "model", "model": "mock"}),
        row(18, "investigation.tool", "COMPLETED", "p3", 5, "risk_investigator", data={"tool": "get_payment"}),
        row(19, "investigation.report", "INVESTIGATION_COMPLETE", "p3", 5, "risk_investigator",
            data={"recommendation": "REJECT"}),
        row(20, "enforcement.decision", "REJECTED", "p3", 5, "risk_worker", reason_code="VERIFIED_PATTERNS",
            data={"advisory_only": True, "verified_patterns": ["cycle", "rapid_movement"]}),
        row(21, "risk.resolution", "REJECTED", "p3", 6, "risk_worker", rule_id="AML-002", reason="verified patterns"),
        row(22, "account.restricted", "RESTRICTED", "p3", 6, agent_ids=["acct-p3-from"], rule_id="AML-003",
            reason_code="REVIEWER_ACTION"),
        row(23, "ground_truth.label", "LABEL", "p2", 7, "simulator", dispute_id="D-1",
            data={"kind": "dispute", "claim_valid": True, "category": "unauthorized_payment"}),
        row(24, "dispute.final_decision", "refund_payment", "p2", 8, "dispute_stub", dispute_id="D-1",
            data={"refund_cents": 25000, "notes": ["refund p5 $250.00: HELD"]}),
    ]
    rows += payment(25, "p5", 25000, "HELD", 9, scheme="dispute_refund", by="bank", signals=("cycle",))
    rows += [
        row(29, "ground_truth.label", "LABEL", None, 10, "simulator", dispute_id="D-2",
            data={"kind": "dispute", "claim_valid": False, "category": "account_falsely_frozen"}),
        row(30, "dispute.final_decision", "keep_frozen", None, 11, "dispute_stub", dispute_id="D-2"),
        row(31, "run.summary", "SUMMARY", None, 12, "simulator"),
    ]
    path = configure(str(tmp_path / "run.jsonl"), strict=True)
    for f in convert(rows, True, new_state())[0]:
        emit(**f)
    emit("simulator", "run_end", attrs={"simulator": {"llm": {"response_mode": "mock", "calls": 9}, "db": "memory"}})
    return read_events(path)


def test_risk_reports_dollars_by_what_each_payment_really_was(tmp_path):
    r = agents.risk(run_events(tmp_path))
    fraud, customers = r["totals"]["fraud"], r["totals"]["customers"]
    assert (fraud["n"], fraud["amount"], fraud["approved"], fraud["blocked"]) == (
        2, 280.0, {"n": 1, "amount": 250.0}, {"n": 1, "amount": 30.0})
    assert (customers["n"], customers["blocked"]) == (2, {"n": 1, "amount": 40.0})  # the refund is not a customer's
    # Blocked splits into final rejections and holds: the layering payment is still on hold, and the
    # customer's payment was held and then rejected.
    assert (fraud["rejected"], fraud["held"]) == ({"n": 0, "amount": 0}, {"n": 1, "amount": 30.0})
    assert (customers["rejected"], customers["held"]) == ({"n": 1, "amount": 40.0}, {"n": 0, "amount": 0})
    # The refund the dispute desk ordered is counted on its own, so a blocked one is visible.
    refunds = r["totals"]["refunds"]
    assert (refunds["n"], refunds["blocked"], refunds["held"]["n"]) == (1, {"n": 1, "amount": 250.0}, 1)
    assert [(x["class"], x["what"], x["n"], x["blocked"]["n"]) for x in r["by_truth"]] == [
        ("fraud", "layering", 1, 1), ("fraud", "unauthorized_payment", 1, 0),
        ("legit", "dispute_refund", 1, 1), ("legit", "legit", 2, 1)]
    assert {(x["path"], x["rule"]): x["n"] for x in r["outcomes"]} == {
        ("APPROVED", "LOW_RISK"): 2, ("HELD->REJECTED", "AML-002"): 1, ("HELD", "AML-001"): 2}


def test_risk_names_each_detector_and_what_it_held_and_what_the_investigator_did(tmp_path):
    r = agents.risk(run_events(tmp_path))
    assert [(x["signal"], x["fired"], x["fraud"], x["legit"]) for x in r["signals"]] == [
        ("cycle", 3, 1, 2), ("rapid_movement", 1, 1, 0)]
    assert r["investigations"] == {"held": 3, "reports": 1, "recommendations": {"REJECT": 1},
                                   "enforcement": {"REJECTED (VERIFIED_PATTERNS)": 1}, "tools": {"get_payment": 1},
                                   "models": ["mock"]}
    (frozen,) = r["freezes"]
    assert (frozen["agent"], frozen["rule"], frozen["fraud"], frozen["released"]) == ("acct-p3-from", "AML-003", False, False)


def test_the_payment_table_is_checked_against_the_simulators_own_summary(tmp_path):
    r = agents.risk(run_events(tmp_path))
    theirs = {"legit": {"APPROVED": 1, "HELD->REJECTED": 1}, "unauthorized_payment": {"APPROVED": 1},
              "layering": {"HELD": 1}}  # the simulator leaves out refunds the bank initiates
    assert r["paths"] == theirs
    assert agents.reconcile_payments(r, None).ok is None
    assert agents.reconcile_payments(r, {"payments": {"by_truth_and_outcome": theirs}}).ok is True
    off = agents.reconcile_payments(r, {"payments": {"by_truth_and_outcome": {**theirs, "layering": {"APPROVED": 1}}}})
    assert off.ok is False and off.detail == ("layering APPROVED: this page 0, summary 1; "
                                              "layering HELD: this page 1, summary 0")


def test_disputes_are_judged_by_the_label_and_followed_to_what_they_set_in_motion(tmp_path):
    d = agents.disputes(run_events(tmp_path))
    assert [(x["id"], x["category"], x["decision"], x["claim"], x["right"]) for x in d["rows"]] == [
        ("D-1", "unauthorized_payment", "refund_payment", True, True),
        ("D-2", "account_falsely_frozen", "keep_frozen", False, True)]
    assert [(x["verdict"], x["ordered"], x["followed"]) for x in d["rows"]] == [
        ("upheld", ["refund $250.00"], ["refund p5 $250.00: HELD"]), ("denied", [], [])]
    assert d["decided_by"] == ["dispute_stub"]
    assert d["remedies"] == {"refunds_ordered": {"n": 1, "amount": 250.0}, "refunds_sent": {"n": 1, "amount": 250.0},
                             "refunds_approved": {"n": 0, "amount": 0}, "refunds_blocked": {"n": 1, "amount": 250.0},
                             "refunds_blocked_by": [{"outcome": "still on hold", "rule": "AML-001", "n": 1,
                                                     "amount": 250.0, "reason": "RISK_HOLD"}],
                             "unfreezes_ordered": 0, "orders": {"refund": 1}}
    assert d["model"] == {"calls": 0, "disputes": 0, "retried": 0, "invalid": 0}
    assert [(c["category"], c["filed"], c["upheld"], c["denied"], c["right"]) for c in d["by_category"]] == [
        ("unauthorized_payment", 1, 1, 0, 1), ("account_falsely_frozen", 1, 0, 1, 1)]


def test_disputes_read_the_remedies_from_the_actions_the_current_simulator_logs(tmp_path):
    """The simulator now says approve_dispute or reject_dispute, and lists the remedies in data.actions and what
    carrying them out did in data.applied. Reading only the first schema's fields counted no refund ordered."""
    rows = payment(1, "p1", 1500, "APPROVED", 1, scheme="service_payment")
    rows += [
        row(5, "ground_truth.label", "LABEL", "p1", 2, "simulator", dispute_id="D-1",
            data={"kind": "dispute", "claim_valid": True, "category": "service_not_delivered"}),
        row(6, "dispute.final_decision", "approve_dispute", "p1", 3, "dispute_agent", dispute_id="D-1",
            data={"dispute_type": "SERVICE_NOT_DELIVERED", "actions": [{"type": "REFUND_PAYMENT", "amount_cents": 1500}],
                  "applied": ["refund p2 $15.00 jonah -> elsie: HELD"]}),
        row(7, "ground_truth.label", "LABEL", None, 4, "simulator", dispute_id="D-2",
            data={"kind": "dispute", "claim_valid": True, "category": "account_falsely_frozen"}),
        row(8, "dispute.final_decision", "approve_dispute", None, 5, "dispute_agent", dispute_id="D-2",
            data={"dispute_type": "FALSELY_FROZEN_ACCOUNT", "actions": [{"type": "UNFREEZE_ACCOUNT"}],
                  "applied": ["account unfrozen"]}),
        row(9, "ground_truth.label", "LABEL", None, 6, "simulator", dispute_id="D-3",
            data={"kind": "dispute", "claim_valid": False, "category": "account_falsely_frozen"}),
        row(10, "dispute.final_decision", "reject_dispute", None, 7, "dispute_agent", dispute_id="D-3",
            data={"dispute_type": "FALSELY_FROZEN_ACCOUNT", "actions": [], "applied": []}),
    ]
    rows += payment(11, "p2", 1500, "REJECTED", 8, scheme="dispute_refund", by="bank")
    path = configure(str(tmp_path / "run.jsonl"), strict=True)
    for f in convert(rows, True, new_state())[0]:
        emit(**f)
    d = agents.disputes(read_events(path))
    assert [(x["id"], x["verdict"], x["ordered"], x["followed"], x["right"]) for x in d["rows"]] == [
        ("D-1", "upheld", ["refund $15.00"], ["refund p2 $15.00 jonah -> elsie: HELD"], True),
        ("D-2", "upheld", ["unfreeze the account"], ["account unfrozen"], True),
        ("D-3", "denied", [], [], True)]
    rem = d["remedies"]
    assert rem["refunds_ordered"] == {"n": 1, "amount": 15.0} and rem["unfreezes_ordered"] == 1
    assert rem["orders"] == {"refund": 1, "unfreeze the account": 1}
    assert rem["refunds_blocked"] == {"n": 1, "amount": 15.0}
    assert [(x["outcome"], x["rule"], x["n"]) for x in rem["refunds_blocked_by"]] == [("rejected", "AML-001", 1)]
    assert d["decided_by"] == ["dispute_agent"]


def test_together_lists_the_hand_offs_and_the_payments_that_cross_all_three_agents(tmp_path):
    events = run_events(tmp_path)
    r, d = agents.risk(events), agents.disputes(events)
    t = agents.together(events, r, d, metrics.headline(events))
    said = {x["what"]: (x["from"], x["to"], x["n"], x["amount"]) for x in t["handoffs"]}
    sim, risk, dispute = agents.LANES
    assert said["payments submitted"] == (sim, risk, 5, 580.0)
    assert said["payments settled"] == (risk, sim, 2, 260.0)
    assert said["payments held or rejected"] == (risk, sim, 3, 320.0)
    assert said["disputes filed"] == (sim, dispute, 2, None)
    assert said["refunds ordered"] == (dispute, risk, 1, 250.0) and said["refunds settled"] == (risk, sim, 0, 0)
    assert t["journeys"] == {"p2  (payment approve, dispute refund_payment)": "p2"}
    assert {x["lane"] for x in t["activity"]} == set(agents.LANES)
    assert agents.standins(events, r, d) == [
        "the town's agents follow the simulator's rule-based mock policy, not a language model",
        "the risk investigator's model is its offline mock",
        "disputes are decided by dispute_stub, the rule-based placeholder"]


def test_a_log_with_no_labels_and_no_named_stand_in_claims_neither():
    events = [ev("tx_sent", "simulator", tx_id="t1", src="a", dst="b", amount=5),
              ev("tx_decision", tx_id="t1", decision="approve")]
    r, d = agents.risk(events), agents.disputes(events)
    assert r["totals"]["fraud"]["n"] == 0 and r["by_truth"][0]["class"] is None and r["paths"] == {}
    assert d["rows"] == [] and agents.standins(events, r, d) == []


def test_autonomy_separates_what_an_agent_decided_alone_from_what_needed_the_reviewer_role(tmp_path):
    events = run_events(tmp_path)
    a = agents.autonomy(events, invariants.check_all(events))
    risk, dispute = agents.LANES[1:]
    assert {(x["who"], x["what"]): (x["n"], x["kind"]) for x in a["who"]} == {
        (risk, "payments decided at the gateway"): (5, "agent alone"),
        (risk, "held payments rejected on verified evidence"): (1, "agent alone"),
        (dispute, "disputes decided"): (2, "agent alone"),
        (agents.REVIEWER, "accounts frozen"): (1, "reviewer role")}
    assert a["totals"] == {"agent alone": 8, "reviewer role": 1, "escalated": 0}
    assert a["budget"]["investigations"] == 1 and a["budget"]["stopped_by_budget"] == 0
    limits = {c.name: c.ok for c in a["limits"]}
    assert limits["a held payment is never released"] and limits["the model's advice alone never rejects a payment"]
    assert limits["only the reviewer role freezes or releases an account"] and "money conserved" in limits


def test_a_limit_is_broken_by_a_released_hold_a_thin_rejection_or_an_agent_that_freezes_by_itself():
    events = [
        ev("tx_sent", "simulator", tx_id="t1", src="a", dst="b", amount=5),
        ev("tx_decision", tx_id="t1", decision="hold"), ev("tx_decision", t=1, tx_id="t1", decision="approve"),
        ev("step", tx_id="t1", decision="REJECTED", attrs={"event_type": "enforcement.decision",
                                                           "data": {"verified_patterns": ["cycle"]}}),
        ev("freeze", agents=["a"], attrs={"reason_code": "OK"}),
    ]
    broken = {c.name: (c.ok, c.offenders) for c in agents.autonomy(events, [])["limits"]}
    assert broken == {"a held payment is never released": (False, ["t1"]),
                      "the model's advice alone never rejects a payment": (False, ["t1"]),
                      "only the reviewer role freezes or releases an account": (False, ["trace"])}
    unjudged = agents.autonomy([ev("tx_decision", tx_id="t2", decision="approve")], [])["limits"]
    assert [c.ok for c in unjudged] == [None, None, None]


def test_tools_lists_only_what_the_run_itself_reports_calling(tmp_path):
    risk = agents.LANES[1]
    assert agents.tools(run_events(tmp_path)) == [
        {"used by": agents.LANES[0], "what": "agents' model, mode mock", "calls": 9},
        {"used by": "all three", "what": "database backend: memory", "calls": None},
        {"used by": risk, "what": "investigator model: mock", "calls": 1},
        {"used by": risk, "what": "investigator tool: get_payment", "calls": 1}]
    call = ev("llm_call", "qwen", request={"model": "qwen-vl-max"}, dispute_id="D-1")
    assert agents.tools([call, call]) == [{"used by": agents.LANES[2], "what": "model qwen: qwen-vl-max", "calls": 2}]
