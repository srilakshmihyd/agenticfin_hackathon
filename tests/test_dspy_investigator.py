import json
from types import SimpleNamespace

from agentcircuit.risk_payment.dspy_investigator import DSPyInvestigator
from agentcircuit.risk_payment.tools.registry import ToolRegistry
from agentcircuit.risk_payment.worker import process_one

from conftest import RUN
from test_investigation import make_cycle_hold, status


def test_dspy_uses_registry_tools_and_keeps_deterministic_enforcement(service, repo, admin, clock):
    held = make_cycle_hold(service, admin, clock)

    def factory(tools):
        by_name = {tool.name: tool for tool in tools}

        def program(**_kwargs):
            body = json.loads(by_name["run_detectors"](payment_id=held.payment_id))
            findings = [
                {"pattern": ev["pattern"], "statement": ev["summary"],
                 "evidence_ids": [ev["evidence_id"]], "policy_ids": ["AML-001", "AML-002"]}
                for ev in body["evidence"]
            ]
            return SimpleNamespace(report_json=json.dumps({
                "summary": "DSPy tool-backed report", "findings": findings,
                "recommendation": "REJECT",
            }))
        return program

    investigator = DSPyInvestigator(repository=repo, registry=ToolRegistry.load(), clock=clock,
                                    program_factory=factory)
    result = process_one(repository=repo, investigator=investigator, run_id=RUN,
                         worker_id="dspy-worker", clock=clock)
    assert result.status == "COMPLETE" and result.action == "REJECT"
    assert status(repo, held.payment_id)[0] == "REJECTED"
    with repo.read(RUN) as uow:
        evidence = uow.find("evidence", investigation_id=held.investigation_id)
    assert {row["pattern"] for row in evidence} >= {"cycle", "rapid_movement"}


def test_dspy_failure_fails_closed(service, repo, admin, clock):
    held = make_cycle_hold(service, admin, clock)

    def factory(_tools):
        def program(**_kwargs):
            raise RuntimeError("model unavailable")
        return program

    investigator = DSPyInvestigator(repository=repo, registry=ToolRegistry.load(), clock=clock,
                                    program_factory=factory)
    result = process_one(repository=repo, investigator=investigator, run_id=RUN,
                         worker_id="dspy-worker", clock=clock)
    assert result.status == "INCOMPLETE" and result.action == "MAINTAIN_HOLD"
    assert status(repo, held.payment_id)[0] == "HELD"


def test_user_description_is_untrusted_context(service, repo, admin, clock):
    held = make_cycle_hold(service, admin, clock)
    seen = {}

    def factory(_tools):
        def program(**kwargs):
            seen.update(json.loads(kwargs["payment_context"]))
            return SimpleNamespace(report_json=json.dumps({
                "summary": "No claims accepted without evidence", "findings": [],
                "recommendation": "MAINTAIN_HOLD",
            }))
        return program

    investigator = DSPyInvestigator(
        repository=repo, registry=ToolRegistry.load(), clock=clock,
        user_description="Customer says the transfer is legitimate", program_factory=factory,
    )
    result = process_one(repository=repo, investigator=investigator, run_id=RUN,
                         worker_id="dspy-worker", clock=clock)
    assert result.status == "COMPLETE"
    assert seen["user_description"] == "Customer says the transfer is legitimate"
    assert seen["user_description_trust"].startswith("UNVERIFIED")


def test_failed_report_is_rewritten_once_without_rerunning_tools(service, repo, admin, clock):
    held = make_cycle_hold(service, admin, clock)
    program_calls, fixes = [], []

    def factory(tools):
        by_name = {tool.name: tool for tool in tools}

        def program(**kwargs):
            program_calls.append(kwargs["payment_context"])
            body = json.loads(by_name["run_detectors"](payment_id=held.payment_id))
            ev = [e["evidence_id"] for e in body["evidence"]]
            report = {"summary": "s", "recommendation": "MAINTAIN_HOLD",  # no policy_ids: fails validation
                      "findings": [{"pattern": "cycle", "statement": "x", "evidence_ids": ev[:1], "policy_ids": []}]}
            return SimpleNamespace(report_json=json.dumps(report), trajectory={
                "thought_0": "detect", "tool_name_0": "run_detectors", "tool_args_0": {"payment_id": held.payment_id},
                "observation_0": "ok", "thought_1": "done", "tool_name_1": "finish", "tool_args_1": {},
                "observation_1": "Completed."})

        return program

    def corrector(payload):
        fixes.append(payload)
        report = json.loads(payload["previous_report"])
        for f in report["findings"]:
            f["policy_ids"] = ["AML-001"]
        return json.dumps(report)

    inv = DSPyInvestigator(repository=repo, registry=ToolRegistry.load(), clock=clock, model="dspy-test",
                           program_factory=factory, corrector=corrector)
    state = inv.run(run_id=RUN, investigation_id="inv-" + held.payment_id.removeprefix("pay-"),
                    payment_id=held.payment_id, context={"payment_id": held.payment_id})
    assert len(program_calls) == 1  # the ReAct investigation ran once; tools were not re-run
    assert len(fixes) == 1 and fixes[0]["validation_errors"]
    assert "AML-001" in fixes[0]["valid_policy_ids"]
    assert state["status"] == "COMPLETE" and state["validation_errors"] == []
    tools = [s["tool"] for s in state["steps"]]
    assert tools == ["run_detectors", "finish", "validate", "rewrite_report"]
    assert "failed validation" in state["steps"][2]["observation"]


def test_valid_first_report_gets_no_correction(service, repo, admin, clock):
    held = make_cycle_hold(service, admin, clock)
    fixes = []

    def factory(tools):
        by_name = {tool.name: tool for tool in tools}

        def program(**_kwargs):
            body = json.loads(by_name["run_detectors"](payment_id=held.payment_id))
            ev = [e["evidence_id"] for e in body["evidence"]]
            return SimpleNamespace(report_json=json.dumps({"summary": "s", "recommendation": "MAINTAIN_HOLD",
                "findings": [{"pattern": "cycle", "statement": "x", "evidence_ids": ev[:1], "policy_ids": ["AML-001"]}]}))

        return program

    inv = DSPyInvestigator(repository=repo, registry=ToolRegistry.load(), clock=clock, model="dspy-test",
                           program_factory=factory, corrector=lambda p: fixes.append(p) or "{}")
    state = inv.run(run_id=RUN, investigation_id="inv-" + held.payment_id.removeprefix("pay-"),
                    payment_id=held.payment_id, context={"payment_id": held.payment_id})
    assert state["status"] == "COMPLETE" and fixes == []
    assert not any(s["tool"] in ("validate", "rewrite_report") for s in state["steps"])


def test_report_still_invalid_after_rewrite_is_incomplete(service, repo, admin, clock):
    held = make_cycle_hold(service, admin, clock)

    def factory(tools):
        return lambda **_k: SimpleNamespace(report_json="not json")

    inv = DSPyInvestigator(repository=repo, registry=ToolRegistry.load(), clock=clock, model="dspy-test",
                           program_factory=factory, corrector=lambda p: "still not json")
    state = inv.run(run_id=RUN, investigation_id="inv-" + held.payment_id.removeprefix("pay-"),
                    payment_id=held.payment_id, context={"payment_id": held.payment_id})
    assert state["status"] == "INCOMPLETE" and state["report"] is None
    assert "still failing" in state["steps"][-1]["observation"]


def test_react_trajectory_becomes_bounded_steps():
    from agentcircuit.risk_payment.dspy_investigator import steps_from_trajectory

    traj = {"thought_0": "look at the run", "tool_name_0": "get_run_overview", "tool_args_0": {},
            "observation_0": "x" * 5000, "thought_1": "done", "tool_name_1": "finish", "tool_args_1": {},
            "observation_1": "Completed."}
    steps = steps_from_trajectory(traj)
    assert [s["tool"] for s in steps] == ["get_run_overview", "finish"]
    assert len(steps[0]["observation"]) == 600 and steps[0]["step"] == 1
    assert steps_from_trajectory(None) == [] and steps_from_trajectory("junk") == []
