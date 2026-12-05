"""The town page's numbers, from hand-built rows in the shape of the simulator's own log."""

import json

from helpers import clean_run  # noqa: F401  (a fixture)
from streamlit.testing.v1 import AppTest

from obs import town


def sim_rows():
    """ada asks jonah for flour, jonah accepts, ada pays him (approved). An attacker pays cass from hiro's
    account (approved). A laundering operation deposits cash from outside town into milo (approved), and milo
    pays cass, its collector (held: no money moves). rook steals overnight. hiro disputes; one action is refused."""
    def action(t, agent, ok=True, result="", **act):
        return {"t": f"2026-12-10T{t}:00+00:00", "kind": "action", "agent": agent, "ok": ok, "result": result,
                "action": act}

    def pay(t, tx, src, dst, cents, decision, label="legit", scheme=None, by="owner"):
        return {"t": f"2026-12-10T{t}:00+00:00", "kind": "payment", "payment_id": tx, "sender": src, "receiver": dst,
                "amount_cents": cents, "decision": decision, "label": label, "scheme": scheme, "initiated_by": by}

    def crime(t, tx, src, dst, cents, decision, pattern):
        return {"t": f"2026-12-10T{t}:00+00:00", "kind": "crime.payment", "case_id": "ML-1", "pattern": pattern,
                "payment_id": tx, "sender": src, "receiver": dst, "amount_cents": cents, "decision": decision}

    return [
        {"t": "2026-12-10T06:00:00+00:00", "kind": "run.start", "seed": 8, "max_actions": 6,
         "agents": {"ada": "honest", "jonah": "honest", "hiro": "honest", "cass": "mule", "milo": "mule"}},
        {"t": "2026-12-10T06:20:00+00:00", "kind": "decision", "agent": "ada", "n_actions": 1, "next": 30},
        action("06:20", "ada", result="sent R-1", type="request_service", target="jonah", service="flour", amount_cents=4500),
        action("06:30", "jonah", result="job J-1", type="accept_request", ref="R-1"),
        pay("07:00", "p1", "ada", "jonah", 4500, "APPROVED"),
        action("07:00", "ada", result="pay-p1 $45.00 to jonah: APPROVED", type="pay", target="jonah", amount_cents=4500,
               memo="for the flour"),
        pay("07:25", "p2", "hiro", "cass", 25000, "APPROVED", "fraud", "unauthorized_payment", "attacker"),
        {"t": "2026-12-10T07:25:00+00:00", "kind": "compromise", "victim": "hiro", "mule": "cass", "payment_id": "p2"},
        {"t": "2026-12-10T07:30:00+00:00", "kind": "crime.case_started", "case_id": "ML-1", "style": "obvious"},
        pay("07:30", "p0", "cash", "milo", 100000, "APPROVED", "fraud", "laundering:cash_deposit", "crime"),
        crime("07:30", "p0", "cash", "milo", 100000, "APPROVED", "cash_deposit"),
        pay("07:40", "p3", "milo", "cass", 3000, "HELD", "fraud", "layering"),
        crime("07:40", "p3", "milo", "cass", 3000, "HELD", "fan_in"),
        {"t": "2026-12-10T07:45:00+00:00", "kind": "crime.case_finished", "case_id": "ML-1", "payments": 2},
        action("07:40", "milo", result="p3 HELD", type="pay", target="cass", amount_cents=3000, memo="consulting"),
        {"t": "2026-12-10T08:25:00+00:00", "kind": "dispute.filed", "dispute_id": "D-1", "claimant": "hiro"},
        action("08:25", "hiro", result="filed D-1", type="dispute", dispute_description="I did not send p2."),
        action("08:30", "hiro", ok=False, result="FAILED: no such job", type="dispute", dispute_description="again"),
        {"t": "2026-12-10T08:50:00+00:00", "kind": "crime.theft", "thief": "rook", "items": 2, "victim": "ada"},
        {"t": "2026-12-10T09:00:00+00:00", "kind": "run.end", "stop_reason": "action cap (6) reached", "actions": 6},
    ]


SUMMARY = {"actions": 6, "failed_actions": 1, "payments": {"total": 4}, "compromises": [{}],
           "actions_by_type": {"request_service": 1, "accept_request": 1, "pay": 2, "dispute": 2},
           "actions_by_agent": {"ada": 2, "jonah": 1, "milo": 1, "hiro": 2},
           "crime": {"cases": [{"case_id": "ML-1", "payments": 2}], "thefts": [{}]}}


def test_the_report_counts_what_the_agents_did_and_only_money_that_moved():
    rep = town.report(sim_rows())
    assert rep["counts"] == {"agents": 5, "honest": 3, "check_ins": 1, "actions": 6, "failed_actions": 1,
                             "payments": 4, "moved_cents": 129500, "compromises": 1, "laundering_cases": 1,
                             "thefts": 1, "disputes_filed": 1, "disputes_decided": 0, "bad_lines": 0}
    who = {a["agent"]: a for a in rep["roster"]}
    assert [a["role"] for a in rep["roster"]][:3] == ["honest"] * 3  # honest agents first, bad actors after
    assert (who["ada"]["paid_cents"], who["jonah"]["received_cents"]) == (4500, 4500)
    assert who["cass"]["received_cents"] == 25000  # the held payment from milo never arrived
    assert (who["milo"]["payments"], who["milo"]["paid_cents"]) == (1, 0)
    assert (who["hiro"]["disputes"], who["hiro"]["failed"]) == (1, 1)  # the refused dispute was not filed
    assert rep["run"]["ended"] and rep["run"]["stop_reason"] == "action cap (6) reached"


def test_money_from_outside_town_is_not_counted_as_a_resident():
    rep = town.report(sim_rows())
    assert "cash" not in {a["agent"] for a in rep["roster"]}
    assert [(a["agent"], a["payments"], a["paid_cents"]) for a in rep["outside"]] == [("cash", 1, 100000)]
    assert {a["agent"] for a in rep["roster"]} == {"ada", "jonah", "hiro", "cass", "milo"}


def test_a_laundering_case_lists_its_steps_in_order_and_names_the_collector():
    rep = town.report(sim_rows())
    assert rep["cases"] == [{"case_id": "ML-1", "style": "obvious", "started": "2026-12-10T07:30:00+00:00",
                             "finished": "2026-12-10T07:45:00+00:00", "collector": "cass", "payments": 2,
                             "cents": 103000, "steps": {"cash_deposit": 1, "fan_in": 1},
                             "decisions": {"APPROVED": 1, "HELD": 1}}]
    assert list(rep["cases"][0]["steps"]) == ["cash_deposit", "fan_in"]
    assert rep["thefts"] == [{"t": "2026-12-10T08:50:00+00:00", "thief": "rook", "victim": "ada", "items": 2}]


def test_truth_edges_and_the_feed_are_the_simulators_own_words():
    rep = town.report(sim_rows())
    assert {(t["label"], t["scheme"], t["initiated_by"]): (t["n"], t["cents"]) for t in rep["truth"]} == {
        ("legit", None, "owner"): (1, 4500), ("fraud", "unauthorized_payment", "attacker"): (1, 25000),
        ("fraud", "layering", "owner"): (1, 3000), ("fraud", "laundering:cash_deposit", "crime"): (1, 100000)}
    assert [(e["src"], e["dst"], e["fraud"]) for e in rep["edges"]] == [
        ("cash", "milo", 1), ("hiro", "cass", 1), ("ada", "jonah", 0), ("milo", "cass", 1)]  # largest first
    newest = rep["feed"][0]
    assert (newest["agent"], newest["ok"], newest["words"]) == ("hiro", False, "again")
    assert newest["result"] == "no such job"  # the page says it was refused; the simulator's prefix would repeat it
    assert [f["words"] for f in rep["feed"] if f["type"] == "pay"] == ["consulting", "for the flour"]


def test_reconcile_is_pending_without_a_summary_and_names_the_count_that_differs():
    rep = town.report(sim_rows())
    assert town.reconcile(rep, None).ok is None
    assert town.reconcile(rep, SUMMARY).ok is True
    off = town.reconcile(rep, {**SUMMARY, "failed_actions": 0})
    assert off.ok is False and off.detail == "failed actions: this page 1, summary 0"
    off = town.reconcile(rep, {**SUMMARY, "crime": {"cases": [{"case_id": "ML-1", "payments": 3}], "thefts": [{}]}})
    assert off.ok is False and off.detail == "laundering payments by case: this page {'ML-1': 2}, summary {'ML-1': 3}"


def test_the_tail_holds_back_a_half_written_line_and_survives_a_line_that_is_not_json(tmp_path):
    path = tmp_path / "sim_events.jsonl"
    path.write_bytes(b'{"kind": "run.start"}\nnot json\n{"kind": "dec')
    tail = town.RawTail(str(path))
    assert [r["kind"] for r in tail.poll()] == ["run.start", "bad_line"]
    with open(path, "ab") as fh:
        fh.write(b'ision", "agent": "ada"}\n')
    assert tail.poll() == [{"kind": "decision", "agent": "ada"}]
    assert town.RawTail(str(tmp_path / "missing.jsonl")).poll() == []
    assert town.run_dir("runs/town-1.obs.jsonl") == town.run_dir("runs/town-1.jsonl") == "runs/town-1"


def test_the_town_page_reads_the_simulators_log_beside_the_run_log(clean_run, tmp_path, monkeypatch):
    (tmp_path / "town-x").mkdir()
    (tmp_path / "town-x" / "sim_events.jsonl").write_text("".join(json.dumps(r) + "\n" for r in sim_rows()))
    (tmp_path / "town-x" / "summary.json").write_text(json.dumps(SUMMARY))
    (tmp_path / "town-x.obs.jsonl").write_bytes(open(clean_run[0], "rb").read())
    monkeypatch.setenv("OBS_RUNS_DIR", str(tmp_path))
    at = AppTest.from_file("../../dashboard.py", default_timeout=30)
    at.query_params["page"] = "town"
    at.run()
    assert not at.exception and not at.error and not at.info
    assert {m.label: m.value for m in at.metric} == {"residents": "5", "check-ins": "1", "actions": "6",
                                                       "payments": "4", "takeovers": "1", "disputes filed": "1"}
    tables = {tuple(df.value.columns): df.value for df in at.dataframe}
    feed = next(v for cols, v in tables.items() if "what they wrote" in cols)
    assert "I did not send p2." in feed["what they wrote"].tolist()
    assert "refused: no such job" in feed["result"].tolist()
    assert "APPROVED: $45.00 to jonah, pay-p1" in feed["result"].tolist()  # decision first: a narrow column keeps it
    crimes = next(v for cols, v in tables.items() if "operation" in cols)
    assert crimes.iloc[0][["operation", "collector", "steps, in order"]].tolist() == [
        "ML-1", "cass", "cash deposit 1, fan in 1"]
    assert any("rook took 2 from ada" in c.value for c in at.caption)
    assert "town activity matches the simulator's summary: PASS" in at.caption[-1].value
