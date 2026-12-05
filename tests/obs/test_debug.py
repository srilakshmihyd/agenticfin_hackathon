"""The operator's view: every way a log can say something broke, where payments stop, where time goes."""

import json
import os
import shutil
import subprocess
import sys
import time

from helpers import clean_run, ev, make_run  # noqa: F401  (clean_run is a fixture)
from streamlit.testing.v1 import AppTest
from test_from_teamlog import NS, payment, row, run_rows, write

from obs import debug, invariants
from obs.events import read_events
from obs.from_teamlog import convert, export, health, new_state


def converted(tmp_path, rows, end=None):
    return write(tmp_path, convert(rows, True, new_state())[0], end)[1]


def said(events, checks=()):
    return [(p["level"], p["what"]) for p in debug.problems(events, checks)]


def test_a_clean_run_reports_no_error_and_puts_every_payment_on_one_path(clean_run):
    events = clean_run[1]
    r = debug.report(events, invariants.check_all(events))
    assert {p["level"] for p in r["problems"]} == {"warn"}  # the stand-in model misreads some receipts
    assert all(p["what"].startswith("model reply failed validation") for p in r["problems"])
    links = {(link["from"], link["to"]): link["n"] for link in r["flow"]}
    sent = sum(e.kind == "tx_sent" for e in events)
    assert links["sent", "received"] == sent == links["received", "approved"] + links["received", "rejected"]
    assert r["in_flight"] == [] and set(r["stages"]) == {"sent to received", "received to first decision"}


def test_each_failure_word_upstream_is_listed_with_its_component_and_its_payment(tmp_path):
    rows = payment(1, "p1", "a", "b", "HELD", 10)
    rows[2]["data"]["reason_codes"] = ["VELOCITY", "ANALYSIS_INCOMPLETE"]
    rows += [
        row(5, "hold.lease", "LEASE_LOST", "p1", 20, "risk_worker", reason_code="LEASE_EXPIRED"),
        row(6, "investigation.node", "SKIPPED", "p1", 21, "risk_investigator", reason_code="BUDGET_EXHAUSTED",
            data={"node": "model", "stop_reason": "max_model_calls"}),
        row(7, "investigation.tool", "FAILED", "p1", 22, "risk_investigator", reason_code="TOOL_ERROR",
            data={"tool": "get_payment", "error": "KeyError: 'pay-9'"}),
        row(8, "investigation.report", "INVESTIGATION_INCOMPLETE", "p1", 23, "risk_investigator"),
        row(9, "run.summary", "SUMMARY", None, 30, "simulator"),
    ]
    found = debug.problems(converted(tmp_path, rows))
    assert [(p["level"], p["component"], p["what"], p["key"]) for p in found] == [  # newest first
        ("warn", "investigator", "investigation.report: INVESTIGATION_INCOMPLETE", "p1"),
        ("error", "investigator", "investigation.tool (get_payment): FAILED", "p1"),
        ("warn", "llm", "investigation.node (model): BUDGET_EXHAUSTED", "p1"),
        ("error", "risk", "hold.lease: LEASE_LOST", "p1"),
        ("warn", "risk", "risk.decision (AML-001): ANALYSIS_INCOMPLETE", "p1"),
    ]
    assert [p["detail"] for p in found][1:3] == ["KeyError: 'pay-9'", "max_model_calls"]
    assert found[1]["at_ns"] == (22 - 10) * NS  # seconds since the first event, not since the epoch


def test_a_malformed_line_a_span_that_raised_and_a_failing_check_are_errors():
    log = [ev("tx_sent", "simulator", tx_id="t1", src="a", dst="b", amount=1),
           ev("tx_decision", t=5, tx_id="t1", decision="approve", attrs={"error": "TimeoutError('qwen')"}),
           ev("obs_error", "obs", t=6, reason="tx_decision.decision must be one of ...", trace_id="t2")]
    assert said(log, invariants.check_all(log + [ev("run_end", "simulator")])) == [
        ("error", "check failed: events received equal events sent"),
        ("error", "check failed: log is complete and well-formed"),
        ("error", "malformed or lost log event"), ("error", "exception in tx_decision")]


def test_a_run_that_was_killed_is_told_apart_from_one_that_finished_or_stopped_itself(tmp_path):
    for name in ("killed", "finished", "stopped", "old"):
        (tmp_path / name).mkdir()
    assert said(converted(tmp_path / "killed", run_rows()[:-1])) == [
        ("error", "run closed without the simulator's summary")]
    fine = {"simulator": {"stop_reason": "action cap (150) reached", "actions": 150, "failed_actions": 0,
                          "llm": {"calls": 85, "errors": 0, "invalid_json": 0}}}
    assert said(converted(tmp_path / "finished", run_rows(), fine)) == []
    bad = {"simulator": {"stop_reason": "error: PolicyFatal: 8 consecutive API failures", "actions": 40,
                         "failed_actions": 2, "llm": {"calls": 30, "errors": 9, "invalid_json": 1}}}
    found = debug.problems(converted(tmp_path / "stopped", run_rows(), bad))
    assert [(p["level"], p["what"], p["detail"]) for p in found] == [
        ("error", "the simulator stopped on an error", "error: PolicyFatal: 8 consecutive API failures"),
        ("warn", "simulator model calls failed", "9 of 30 calls"),
        ("warn", "simulator model replies were not valid JSON", "1 of 30 calls"),
        ("warn", "simulator actions were refused", "2 of 40 actions")]
    assert said(converted(tmp_path / "old", run_rows())) == []  # exported before health was recorded: no claim


def test_export_puts_the_simulators_own_account_of_its_run_on_run_end(tmp_path):
    run = tmp_path / "town-x"
    run.mkdir()
    (run / "events.jsonl").write_text("".join(json.dumps(r) + "\n" for r in run_rows()))
    (run / "summary.json").write_text(json.dumps({
        "stop_reason": "error: KeyError: 'acct-x'", "actions": 12, "failed_actions": 1, "balances": {},
        "llm": {"calls": 9, "errors": 2, "invalid_json": 0, "prompt_tokens": 100, "response_mode": "mock"},
        "db": {"backend": "memory", "database": None}}))
    out = str(tmp_path / "x.obs.jsonl")
    export(str(run), out)
    assert read_events(out)[-1].attrs["simulator"] == {
        "stop_reason": "error: KeyError: 'acct-x'", "actions": 12, "failed_actions": 1, "db": "memory",
        "llm": {"calls": 9, "errors": 2, "invalid_json": 0, "response_mode": "mock"}}
    assert ("error", "the simulator stopped on an error") in said(read_events(out))
    assert health(str(tmp_path / "missing")) == {}


def stuck_log():
    """t1 was never received. t2 was received and never decided. t3 is held. t4 was held, then rejected.
    D-1 was filed and never decided. The last event is at 100 s."""
    def sent(tx, at):
        return ev("tx_sent", "simulator", t=at * NS, tx_id=tx, src="a", dst="b", amount=1)

    return [
        sent("t1", 10),
        sent("t2", 20), ev("tx_received", t=21 * NS, tx_id="t2"),
        sent("t3", 30), ev("tx_received", t=31 * NS, tx_id="t3"),
        ev("tx_decision", t=31 * NS, dur=2 * NS, tx_id="t3", decision="hold"),
        sent("t4", 40), ev("tx_received", t=40 * NS, tx_id="t4"),
        ev("tx_decision", t=41 * NS, tx_id="t4", decision="hold"),
        ev("tx_decision", t=50 * NS, tx_id="t4", decision="reject"),
        ev("dispute_filed", "simulator", t=60 * NS, dispute_id="D-1", trace_id="tr-D-1"),
        ev("freeze", t=70 * NS, agents=["a", "b"]), ev("unfreeze", t=80 * NS, agents=["b"]),
        ev("step", t=100 * NS),
    ]


def test_in_flight_names_the_stage_each_payment_stopped_at_and_how_long_it_has_waited():
    rows = debug.in_flight(stuck_log())
    assert [(r["id"], r["stage"], r["waiting_on"], r["waiting_ns"] // NS, r["key"]) for r in rows] == [
        ("t1", "sent, not received", "risk", 90, "t1"),
        ("t2", "received, not decided", "risk", 79, "t2"),
        ("t3", "held, not resolved", "investigator", 67, "t3"),
        ("D-1", "dispute filed, not decided", "dispute", 40, "tr-D-1")]


def test_flow_counts_every_payment_once_and_follows_holds_freezes_and_disputes():
    links = {(link["from"], link["to"]): link["n"] for link in debug.flow(stuck_log())}
    assert links == {("sent", "not received"): 1, ("sent", "received"): 3, ("received", "undecided"): 1,
                     ("received", "held"): 2, ("held", "still held"): 1, ("held", "rejected after review"): 1,
                     ("frozen", "still frozen"): 1, ("frozen", "unfrozen"): 1, ("disputes", "dispute undecided"): 1}


def test_a_dropped_received_event_shows_as_a_payment_that_skipped_a_stage(tmp_path):
    events = make_run(tmp_path / "run.jsonl", fault="drop_received")
    links = {(link["from"], link["to"]): link["n"] for link in debug.flow(events)}
    assert links["sent", "not received"] == 1
    assert links.get(("not received", "approved"), 0) + links.get(("not received", "rejected"), 0) == 1


def test_hand_offs_slow_spans_and_silences_are_measured_on_the_logs_own_clock():
    log = stuck_log()
    stages = debug.stages(log)
    assert stages["sent to received"] == {"n": 3, "p50": 1 * NS, "p95": 1 * NS, "max": 1 * NS}
    assert stages["received to first decision"]["max"] == 2 * NS and stages["hold to resolution"]["p50"] == 9 * NS
    (slow,) = debug.slowest(log)
    assert (slow["ns"], slow["what"], slow["key"], slow["at_ns"]) == (2 * NS, "tx_decision", "t3", 21 * NS)
    quiet = debug.silences(log, n=2)
    assert [(g["ns"] // NS, g["at_ns"] // NS, g["after"], g["before"]) for g in quiet] == [
        (20, 70, "risk: unfreeze", "risk: step"), (10, 0, "simulator: tx_sent", "simulator: tx_sent")]
    assert debug.report([])["problems"] == [] and debug.silences([]) == [] and debug.report([])["span_ns"] == 0


def test_the_command_prints_the_report_and_exits_nonzero_only_when_something_is_an_error(clean_run, tmp_path):
    make_run(tmp_path / "bad.jsonl", fault="dup_decision")
    good = subprocess.run([sys.executable, "-m", "obs.debug", clean_run[0]], capture_output=True, text=True)
    bad = subprocess.run([sys.executable, "-m", "obs.debug", str(tmp_path / "bad.jsonl")], capture_output=True, text=True)
    assert good.returncode == 0 and "LONGEST SILENCES" in good.stdout
    assert bad.returncode == 1 and "check failed: one terminal decision per transaction" in bad.stdout


def open_debug(runs_dir, monkeypatch):
    monkeypatch.setenv("OBS_RUNS_DIR", str(runs_dir))
    at = AppTest.from_file("../../dashboard.py", default_timeout=30)
    at.query_params["debug"] = "1"
    return at.run()


def test_the_debug_view_lists_problems_and_draws_the_flow_and_the_timeline_of_a_picked_trace(tmp_path, monkeypatch):
    make_run(tmp_path / "run.jsonl", fault="dup_decision")
    (tmp_path / "run.log").write_text("run run: policy=mock\nTraceback (most recent call last):\nKeyError: 'x'\n")
    at = open_debug(tmp_path, monkeypatch)
    assert not at.exception
    assert [s.value[:8] for s in at.subheader] == ["Problems", "Flow", "Latency", "Trace"]
    assert at.subheader[0].value.startswith("Problems: 1 errors")
    assert "ERROR" in at.dataframe[0].value["level"].tolist()
    assert "KeyError: 'x'" in at.code[0].value and "complete" in at.caption[0].value
    assert at.selectbox(key="debug_group").options[0] == "Problems" and len(at.get("plotly_chart")) == 3
    assert "check failed: one terminal decision" in at.selectbox(key="debug_pick").value
    assert "Rule that fired" in " ".join(m.value for m in at.markdown)  # the offending payment's own story


def test_the_debug_view_says_stalled_when_an_unfinished_log_stops_growing(tmp_path, monkeypatch):
    make_run(tmp_path / "full.jsonl")
    data = (tmp_path / "full.jsonl").read_bytes()
    (tmp_path / "full.jsonl").unlink()
    (tmp_path / "run.jsonl").write_bytes(data[: len(data) // 2])
    monkeypatch.setenv("OBS_STALL_S", "0")
    at = open_debug(tmp_path, monkeypatch)
    assert not at.exception and "STALLED" in at.caption[0].value
    assert "has not ended" in at.error[0].value


def test_a_run_that_printed_and_never_logged_is_shown_even_with_no_run_log_at_all(tmp_path, monkeypatch):
    out = tmp_path / "town-dead.log"
    out.write_text("could not start: ServerSelectionTimeoutError: no primary\n")
    os.utime(out, (time.time() - 60, time.time() - 60))
    at = open_debug(tmp_path, monkeypatch)
    assert not at.exception and "never logged an event" in at.error[0].value
    assert "could not start" in at.code[0].value


def test_the_agent_pages_are_untouched_unless_debug_is_asked_for(clean_run, tmp_path, monkeypatch):
    shutil.copy(clean_run[0], tmp_path / "run.jsonl")
    monkeypatch.setenv("OBS_RUNS_DIR", str(tmp_path))
    for slug in ("town", "risk", "disputes", "together"):
        at = AppTest.from_file("../../dashboard.py", default_timeout=30)
        at.query_params["page"] = slug
        assert "Problems" not in [s.value[:8] for s in at.run().subheader]
    at = AppTest.from_file("../../dashboard.py", default_timeout=30)
    at.query_params["page"] = "debug"
    assert [s.value[:8] for s in at.run().subheader][0] == "Problems"
