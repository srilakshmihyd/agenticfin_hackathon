"""The shared-log adapter, and the rules it needed, tested on hand-built rows in the team's shape."""

import json

import pytest
from helpers import ev
from streamlit.testing.v1 import AppTest

import verify
from obs import configure, emit, invariants, metrics, provenance
from obs.events import read_events
from obs.from_teamlog import balances, convert, export, new_state

NS = 1_000_000_000


def row(seq, what, decision, tx=None, at=0, component="risk_payment", **kw):
    data = kw.pop("data", {})
    return {"seq": seq, "pid": 7, "recorded_at_ns": at * NS, "event_type": what, "decision": decision,
            "trace_id": f"tr-{tx}", "span_id": f"s{seq}", "parent_span_id": None, "component": component,
            "transaction_id": tx, "reason_code": "OK", "reason": "", "rule_id": None, "attempt": None,
            "agent_ids": [], "data": data, **kw}


def payment(seq, tx, src, dst, decision, at, fraud=False, roles=("honest", "honest"), cycle=()):
    """The rows upstream writes for one payment: sent, received, decision, then the label."""
    who = {"sender_id": f"acct-{src}", "receiver_id": f"acct-{dst}", "amount_cents": 1000}
    label = {"is_fraud": fraud, "scheme": "layering" if fraud else None,
             "sender_role": roles[0], "receiver_role": roles[1]}
    return [
        row(seq, "transaction.sent", "SENT", tx, at, "simulator", agent_ids=[src, dst], **who),
        row(seq + 1, "transaction.received", "RECEIVED", tx, at + 1, **who),
        row(seq + 2, "risk.decision", decision, tx, at + 3, rule_id=None if decision == "APPROVED" else "AML-001",
            data={"cycle_account_ids": list(cycle)}, **who),
        row(seq + 3, "ground_truth.label", "LABEL", tx, at + 3, "simulator", data=label, **who),
    ]


def run_rows():
    """a pays b (clean, approved). cass pays milo (fraud, approved). milo pays cass back: held as a
    cycle, then rejected. cass is restricted and later recovered. A dispute is decided."""
    rows = payment(1, "p1", "a", "b", "APPROVED", 10)
    rows += payment(5, "p2", "cass", "milo", "APPROVED", 20, fraud=True, roles=("mule", "mule"))
    rows += payment(9, "p3", "milo", "cass", "HELD", 30, fraud=True, roles=("mule", "mule"),
                    cycle=("acct-milo", "acct-cass"))
    rows += [
        row(13, "investigation.tool", "COMPLETED", "p3", 40, "risk_investigator", data={"tool": "get_payment"}),
        row(14, "risk.resolution", "REJECTED", "p3", 41, "risk_worker", rule_id="AML-002"),
        row(15, "account.restricted", "RESTRICTED", None, 42, agent_ids=["acct-cass"], rule_id="AML-003"),
        row(16, "account.recovered", "RECOVERED", None, 50, agent_ids=["acct-cass"]),
        row(17, "dispute.final_decision", "reject_dispute", "p3", 51, "dispute_stub", dispute_id="D-1"),
        row(18, "run.summary", "SUMMARY", None, 60, "simulator"),
    ]
    return rows


def write(tmp_path, fields, end=None):
    path = configure(str(tmp_path / "run.jsonl"), strict=False)
    for f in fields:
        emit(**f)
    emit("simulator", "run_end", attrs=end or {})
    return path, read_events(path)


def test_a_real_shaped_run_converts_to_a_log_that_passes_the_checks_and_both_recomputes(tmp_path):
    fields, used = convert(run_rows(), True, new_state())
    path, events = write(tmp_path, fields)
    h = metrics.headline(events)
    counts = h["counts"]
    assert used == 18
    assert [counts[k] for k in ("sent", "received", "approved", "rejected", "held", "labelled")] == [3, 3, 2, 1, 0, 3]
    by_name = {c.name: c.ok for c in invariants.check_all(events)}
    assert by_name.pop("money conserved") is None  # no summary.json given here
    assert all(by_name.values()), by_name
    assert verify.headline(verify.load(path)) == h


def test_ground_truth_comes_from_the_simulators_label_and_names_only_the_bad_actors(tmp_path):
    _, events = write(tmp_path, convert(run_rows(), True, new_state())[0])
    sent = {e.tx_id: e for e in events if e.kind == "tx_sent"}
    assert [sent[t].truth for t in ("p1", "p2", "p3")] == [False, True, True]
    assert sent["p2"].attrs["fraud_agents"] == ["acct-cass", "acct-milo"]
    h = metrics.headline(events)
    assert [h["confusion"][k] for k in ("tp", "fp", "fn", "tn")] == [1, 0, 1, 2]  # cass frozen, milo not
    assert [h["confusion_tx"][k] for k in ("tp", "fp", "fn", "tn")] == [1, 0, 1, 1]  # p3 stopped, p2 not


def test_a_scam_victim_is_not_counted_as_a_fraud_agent(tmp_path):
    rows = payment(1, "p1", "ada", "vince", "APPROVED", 10, fraud=True, roles=("honest", "scammer"))
    _, events = write(tmp_path, convert(rows, True, new_state())[0])
    c = metrics.headline(events)["confusion"]
    assert (c["fn"], c["tn"]) == (1, 1)


def test_the_decision_spans_the_risk_services_time_and_carries_its_cycle(tmp_path):
    _, events = write(tmp_path, convert(run_rows(), True, new_state())[0])
    first = next(e for e in events if e.kind == "tx_decision" and e.tx_id == "p3")
    cycle = next(e for e in events if e.kind == "cycle_detected")
    assert (first.decision, first.rule, first.t_end_ns - first.t_start_ns) == ("hold", "AML-001", 2 * NS)
    assert (cycle.tx_id, cycle.agents) == ("p3", ["acct-milo", "acct-cass"])
    assert metrics.headline(events)["latency_ns"]["risk"] == {"n": 3, "p50": 2 * NS, "p95": 2 * NS, "p99": 2 * NS}


@pytest.mark.parametrize("cut", range(19))
def test_following_a_run_in_two_polls_gives_the_same_events_as_one_snapshot(cut):
    rows = run_rows()
    whole, _ = convert(rows, True, new_state())
    state = new_state()
    first, used = convert(rows[:cut], False, state)
    rest, _ = convert(rows[used:], True, state)
    assert used <= cut and first + rest == whole and state["ended"]


def test_an_unknown_decision_or_component_and_a_lost_upstream_event_all_turn_the_log_red(tmp_path):
    for damage in ("decision", "component", "gap"):
        rows = run_rows()
        if damage == "decision":
            rows[2]["decision"] = "ESCALATED"
        elif damage == "component":
            rows[12]["component"] = "settlement_agent"
        else:
            del rows[12]
        (tmp_path / damage).mkdir()
        _, events = write(tmp_path / damage, convert(rows, True, new_state())[0])
        checks = {c.name: c.ok for c in invariants.check_all(events)}
        assert checks["log is complete and well-formed"] is False, damage


def test_export_reads_a_run_directory_and_judges_money_from_its_summary(tmp_path):
    run = tmp_path / "town-x"
    run.mkdir()
    (run / "events.jsonl").write_text("".join(json.dumps(r) + "\n" for r in run_rows()))
    start = {"a": 5000, "b": 5000, "cass": 5000, "milo": 5000}
    end = {"a": 4000, "b": 6000, "cass": 4000, "milo": 6000}
    for name, final, ok in (("good", end, True), ("leak", {**end, "milo": 6100}, False)):
        (run / "summary.json").write_text(json.dumps(
            {"balances": {a: {"start": start[a], "end": final[a]} for a in start}}))
        out = str(tmp_path / f"{name}.obs.jsonl")
        assert export(str(run), out) == 20  # 18 rows, one cycle, run_end
        money = invariants.check_all(read_events(out))[0]
        assert (money.name, money.ok) == ("money conserved", ok)
    assert balances(str(tmp_path / "missing"), {}) == {}


def test_a_hold_may_end_in_a_reject_but_never_in_an_approval():
    sent = ev("tx_sent", "simulator", tx_id="t1", src="a", dst="b", amount=1)

    def verdict(*words):
        log = [sent, ev("tx_received", tx_id="t1")] + [ev("tx_decision", tx_id="t1", decision=w) for w in words]
        return invariants.check_all(log + [ev("run_end", "simulator")])[2].ok

    assert verdict("hold") and verdict("hold", "reject") and verdict("approve")
    assert verdict("hold", "approve") is False and verdict("reject", "reject") is False
    assert verdict("approve", "reject") is False


def test_an_approval_is_legal_again_once_the_agent_is_unfrozen():
    def verdict(decided_at):
        return invariants.check_all([
            ev("tx_sent", "simulator", tx_id="t1", src="a", dst="b", amount=1),
            ev("freeze", t=100, agents=["a"]), ev("unfreeze", t=200, agents=["a"]),
            ev("tx_decision", t=decided_at, tx_id="t1", decision="approve"),
        ])[1].ok

    assert verdict(50) and verdict(250) and verdict(150) is False


def test_the_dashboard_renders_a_converted_run_with_both_matrices_and_the_held_payments_story(tmp_path, monkeypatch):
    write(tmp_path, convert(run_rows(), True, new_state())[0])
    monkeypatch.setenv("OBS_RUNS_DIR", str(tmp_path))
    at = AppTest.from_file("../../dashboard.py", default_timeout=30)
    at.query_params["page"] = "risk"
    at.run()
    assert not at.exception and not at.error
    heads = [s.value for s in at.subheader]
    assert "Confusion matrix (agents)" in heads and "Confusion matrix (payments)" in heads
    at.selectbox(key="risk_group").select("Flagged cycles").run()
    text = " ".join(m.value for m in at.markdown)
    assert "Rule that fired: `AML-001`" in text and "Flagged cycle" in text and "Dispute outcome" in text


def test_a_restriction_that_names_its_payment_gives_the_fraud_scheme_a_time_to_detect(tmp_path):
    rows = run_rows()
    rows[14]["transaction_id"] = "p3"  # account.restricted, as the gateway now logs it
    _, events = write(tmp_path, convert(rows, True, new_state())[0])
    (ring,) = metrics.ttd_rows(events)
    assert (ring["ring_id"], ring["hops"], ring["tx"], ring["detected_by"]) == ("layering", 2, 2, "p3")
    assert ring["ns"] == (42 - 20) * NS  # first layering hop sent at 20 s, account restricted at 42 s
    assert verify.headline(verify.load(str(tmp_path / "run.jsonl"))) == metrics.headline(events)


def test_the_gateway_logs_the_payment_behind_a_restriction_and_still_works_without_one(service, reviewer, admin):
    from agentcircuit.contracts import Account
    from agentcircuit.shared.observability import capture_events

    for name in ("a", "b"):
        service.open_account(Account(run_id="run-1", account_id=name, agent_id=f"agent-{name}", currency="USD",
                                     balance_cents=1000), caller=admin)
    with capture_events() as log:
        service.restrict_account(run_id="run-1", account_id="a", reason="x", evidence_ids=[], caller=reviewer,
                                 payment_id="pay-123")
        service.restrict_account(run_id="run-1", account_id="b", reason="x", evidence_ids=[], caller=reviewer)
    assert [e["transaction_id"] for e in log if e["event_type"] == "account.restricted"] == ["pay-123", None]


def test_measured_start_and_end_become_spans_and_model_time_is_reported_apart(tmp_path):
    rows = run_rows()
    rows[10].update(start_ns=500, end_ns=500 + NS // 2)  # p3's risk.decision: measured, so it wins over received
    rows[12].update(start_ns=10, end_ns=10 + 3 * NS)  # a tool call
    rows.insert(12, row(13, "investigation.node", "COMPLETED", "p3", 39, "risk_investigator",
                        data={"node": "model"}, start_ns=7, end_ns=7 + 4 * NS))
    for seq, r in enumerate(rows, start=1):
        r["seq"] = seq
    _, events = write(tmp_path, convert(rows, True, new_state())[0])
    lat = metrics.headline(events)["latency_ns"]
    assert lat["llm"] == {"n": 1, "p50": 4 * NS, "p95": 4 * NS, "p99": 4 * NS}
    assert lat["investigator"]["p50"] == 3 * NS
    assert lat["risk"] == {"n": 3, "p50": 2 * NS, "p95": 2 * NS, "p99": 2 * NS}  # two unmeasured, one 0.5 s
    held = next(e for e in events if e.kind == "tx_decision" and e.tx_id == "p3")
    assert held.t_end_ns - held.t_start_ns == NS // 2 and held.t_end_ns == 33 * NS


def test_the_gateway_and_investigator_log_how_long_their_work_took(service, admin, clock, events):
    from conftest import RUN, open_accounts, pay

    open_accounts(service, admin, ["a", "b"])
    pay(service, clock, "a", "b", 100)
    (decision,) = [e for e in events if e["event_type"] == "risk.decision"]
    assert decision["run_id"] == RUN and 0 < decision["end_ns"] - decision["start_ns"] < NS
    assert all(e["start_ns"] is None for e in events if e["event_type"] != "risk.decision")


def qwen(seq, attempt, passed, at, **data):
    """One model attempt as the dispute agent logs it: the exchange, its validation and its timing."""
    errors = [] if passed else ["Unknown policy ID", "Refund exceeds original payment"]
    body = {"attempt": attempt, "retry_count": attempt - 1, "request": {"model": "qwen-max", "messages": "[OMITTED]"},
            "raw_response": '{"recommended_decision": "refund_payment"}', "error": None,
            "validation": {"passed": passed, "errors": errors}, **data}
    return row(seq, "qwen.call", "validation_passed" if passed else "validation_failed", "p1", at, "dispute_agent",
               dispute_id="D-1", start_ns=1000, end_ns=1000 + 2 * NS, data=body)


def dispute_rows():
    """D-1: a true claim about payment p1, taken by the dispute agent: one failed model attempt, a retry,
    a refund. D-2 and D-4 have no payment behind them and get the same answer. D-3 is still open."""
    def filed(seq, dispute, valid, at, tx=None):
        return row(seq, "ground_truth.label", "LABEL", tx, at, "simulator", dispute_id=dispute,
                   trace_id=f"tr-{tx or dispute}", data={"kind": "dispute", "claim_valid": valid})

    def decided(seq, dispute, word, at, tx=None, component="dispute_stub"):
        return row(seq, "dispute.final_decision", word, tx, at, component, dispute_id=dispute,
                   trace_id=f"tr-{tx or dispute}")

    return payment(1, "p1", "a", "b", "APPROVED", 10) + [
        filed(5, "D-1", True, 20, "p1"), qwen(6, 1, False, 23), qwen(7, 2, True, 26),
        decided(8, "D-1", "refund_payment", 27, "p1", "dispute_agent"),
        filed(9, "D-2", False, 30), decided(10, "D-2", "keep_frozen", 31),
        filed(11, "D-3", True, 32),
        filed(12, "D-4", True, 33), decided(13, "D-4", "keep_frozen", 34),
        row(14, "run.summary", "SUMMARY", None, 60, "simulator"),
    ]


def test_each_dispute_is_scored_against_the_simulators_label_and_both_recomputes_agree(tmp_path):
    path, events = write(tmp_path, convert(dispute_rows(), True, new_state())[0])
    h = metrics.headline(events)
    assert h["disputes"] == {"decided": 3, "upheld": 1, "denied": 2, "human_review": 0, "labelled": 3, "undecided": 1}
    assert [h["confusion_disputes"][k] for k in ("tp", "fp", "fn", "tn")] == [1, 0, 1, 1]  # D-1, none, D-4, D-2
    assert verify.headline(verify.load(path)) == h
    assert not [c.name for c in invariants.check_all(events) if c.ok is False]


def test_a_qwen_call_becomes_the_model_exchange_and_the_validation_that_judged_it(tmp_path):
    _, events = write(tmp_path, convert(dispute_rows(), True, new_state())[0])
    calls = [e for e in events if e.kind == "llm_call"]
    checks = [e for e in events if e.kind == "validation"]
    assert [(e.component, e.attempt, e.dispute_id, e.t_end_ns - e.t_start_ns) for e in calls] == [
        ("qwen", 1, "D-1", 2 * NS), ("qwen", 2, "D-1", 2 * NS)]
    assert calls[0].request == {"model": "qwen-max", "messages": "[OMITTED]"}
    assert calls[0].response == '{"recommended_decision": "refund_payment"}' and "request" not in calls[0].attrs["data"]
    assert [(e.decision, e.attempt, e.reason) for e in checks] == [
        ("invalid", 1, "Unknown policy ID; Refund exceeds original payment"), ("valid", 2, None)]
    assert [e.parent_id for e in checks] == [e.span_id for e in calls]
    lat = metrics.headline(events)["latency_ns"]
    assert lat["qwen"] == {"n": 2, "p50": 2 * NS, "p95": 2 * NS, "p99": 2 * NS} and "dispute" not in lat


def test_a_qwen_call_logged_without_a_body_says_so_and_an_unknown_validation_word_turns_the_log_red(tmp_path):
    rows = dispute_rows()
    del rows[5]["data"]["request"]
    rows[6]["decision"] = "COMPLETED"  # a real upstream word, but not one a validation can end in
    _, events = write(tmp_path, convert(rows, True, new_state())[0])
    assert [e.request for e in events if e.kind == "llm_call"][0] == {"logged_upstream": False}
    checks = {c.name: c.ok for c in invariants.check_all(events)}
    assert checks["log is complete and well-formed"] is False


def test_the_picker_lists_every_dispute_under_its_own_id_and_opens_only_its_own_events(tmp_path):
    _, events = write(tmp_path, convert(dispute_rows(), True, new_state())[0])
    picks = provenance.groups(events, [])["Disputes"]
    assert picks == {"D-1  (refund_payment, retried)": "p1", "D-2  (keep_frozen)": "tr-D-2",
                     "D-4  (keep_frozen)": "tr-D-4"}
    assert [(e.kind, e.dispute_id) for _, e in provenance.trace(events, "tr-D-2")] == [
        ("dispute_filed", "D-2"), ("dispute_decision", "D-2")]
    assert provenance.trace(events, None) == []
    lone = ev("freeze", agents=["x"], trace_id="tr-9")  # a restriction that names no payment
    assert provenance.groups([lone], [])["Frozen agents"] == {"x  (frozen by no single payment)": "tr-9"}


def test_the_dashboard_scores_disputes_and_shows_the_exchange_behind_the_one_that_is_picked(tmp_path, monkeypatch):
    write(tmp_path, convert(dispute_rows(), True, new_state())[0])
    monkeypatch.setenv("OBS_RUNS_DIR", str(tmp_path))
    at = AppTest.from_file("../../dashboard.py", default_timeout=30)
    at.query_params["page"] = "disputes"
    at.run()
    assert not at.exception and not at.error
    assert "Confusion matrix (disputes)" in [s.value for s in at.subheader]
    assert "dispute_agent, dispute_stub" in " ".join(c.value for c in at.caption)  # who decided, by name
    at.selectbox(key="dispute_pick").select("D-1  (refund_payment, retried)").run()
    text = " ".join(m.value for m in at.markdown)
    assert len(at.expander) == 2 and any("Unknown policy ID" in w.value for w in at.warning)
    assert "Dispute outcome (D-1): refund_payment" in text and "the claim is true" in text
    at.selectbox(key="dispute_pick").select("D-2  (keep_frozen)").run()
    text = " ".join(m.value for m in at.markdown)
    assert "Dispute outcome (D-2): keep_frozen" in text and "the claim is false" in text and "D-4" not in text


def test_a_wall_clock_set_back_mid_run_is_reported_and_does_not_reorder_what_happened(tmp_path):
    rows = run_rows()
    for r in rows[8:]:  # the clock loses 25 s just before milo pays cass back, the hop that closes the cycle
        r["recorded_at_ns"] -= 25 * NS
    _, events = write(tmp_path, convert(rows, True, new_state())[0])
    (step,) = [e for e in events if e.rule == "clock_step"]
    assert "stepped back 18.000 s at seq 9" in step.reason  # the row above was stamped 23 s, this one 5 s
    assert [e.t_start_ns // NS for e in events if e.kind == "tx_sent"] == [10, 20, 23]
    assert not [c.name for c in invariants.check_all(events) if c.ok is False]
    jitter = run_rows()
    jitter[2]["recorded_at_ns"] -= 2 * NS + 5_000  # stamped 5 microseconds before the row above it: not a step
    assert not [f for f in convert(jitter, True, new_state())[0] if f.get("rule") == "clock_step"]
