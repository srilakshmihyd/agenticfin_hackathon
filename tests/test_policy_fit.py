import json
from datetime import datetime, timezone

from agentcircuit.contracts import Evidence, EvidenceSource, EvidenceStatus
from agentcircuit.risk_payment.policy import NO_POLICY, POLICY_CATALOG, POLICY_EVIDENCE, policy_guide
from agentcircuit.risk_payment.reports import validate_report

NOW = datetime(2026, 12, 5, 12, tzinfo=timezone.utc)


def ev(eid, tool, pattern=None):
    return Evidence(run_id="r", evidence_id=eid, investigation_id="inv", source=EvidenceSource.INTERNAL,
                    status=EvidenceStatus.VERIFIED, tool=tool, summary="s", pattern=pattern, issued_at=NOW)


ISSUED = {e.evidence_id: e for e in [
    ev("e-search", "search_transactions"), ev("e-acct", "get_account"), ev("e-overview", "get_run_overview"),
    ev("e-det", "run_detectors", "cycle"), ev("e-events", "search_events")]}


def report(*findings):
    return json.dumps({"summary": "s", "recommendation": "NO_ACTION", "findings": [
        {"pattern": p, "statement": "x", "evidence_ids": e, "policy_ids": pol} for p, e, pol in findings]})


def test_the_reported_mismatch_is_now_rejected():
    """The live run cited payment-limit rules for 'transfers over $200' using only a transfer search."""
    out = validate_report(report(("transfers_over_200", ["e-search"], ["POL-004", "POL-005"])), ISSUED)
    assert not out.passed
    assert any("cites POL-004" in e and "get_account" in e for e in out.errors)
    assert any("cites POL-005" in e for e in out.errors)


def test_fact_only_finding_can_cite_none():
    assert validate_report(report(("transfers_over_200", ["e-search"], [NO_POLICY])), ISSUED).passed


def test_none_cannot_be_mixed_with_policies():
    out = validate_report(report(("x", ["e-search"], [NO_POLICY, "AML-001"])), ISSUED)
    assert not out.passed and any("combines NONE" in e for e in out.errors)


def test_fitting_citations_pass():
    assert validate_report(report(
        ("limit_exceeded", ["e-acct", "e-search"], ["POL-004"]),   # limit + amount
        ("daily_total", ["e-acct", "e-search"], ["POL-005"]),
        ("cycle", ["e-det"], ["AML-001"]),
        ("restriction_status", ["e-overview"], ["AML-003"]),
    ), ISSUED).passed


def test_partial_evidence_is_not_enough():
    # POL-004 needs both the account limit and an amount; the account record alone is not enough
    assert not validate_report(report(("limit", ["e-acct"], ["POL-004"])), ISSUED).passed
    # AML-002 is about detector patterns, a run overview cannot support it
    assert not validate_report(report(("x", ["e-overview"], ["AML-002"])), ISSUED).passed


def test_unknown_policy_and_unissued_evidence_still_rejected():
    out = validate_report(report(("x", ["e-nope"], ["NOT-A-POLICY"])), ISSUED)
    assert any("not issued" in e for e in out.errors) and any("unknown policy" in e for e in out.errors)


def test_every_policy_has_an_evidence_rule_and_is_in_the_prompt_guide():
    assert set(POLICY_EVIDENCE) == set(POLICY_CATALOG)
    guide = policy_guide()
    for pid in POLICY_CATALOG:
        assert pid in guide
    assert NO_POLICY in guide and "Cite only with evidence from" in guide


def test_evidence_rules_name_real_tools():
    import tomllib
    from pathlib import Path

    tools = set(tomllib.loads(Path("agentcircuit/risk_payment/tools/tools.toml").read_text())["tools"])
    tools.add("reviewer_attestation")  # issued by the gateway, not a model tool
    for pid, groups in POLICY_EVIDENCE.items():
        for group in groups:
            assert group <= tools, (pid, group - tools)
