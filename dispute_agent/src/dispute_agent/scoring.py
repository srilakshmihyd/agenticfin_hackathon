from __future__ import annotations

from typing import Mapping

from dispute_agent.contracts import (
    ConfidenceBreakdown,
    DisputeAnalysis,
    DisputeType,
    ToolResult,
)

WEIGHTS = {
    "evidence": 0.35,
    "ledger": 0.30,
    "policy": 0.20,
    "complete": 0.15,
}

REQUIRED_TOOLS = frozenset({
    "get_payment", "get_account_status", "verify_ledger", "get_risk_evidence",
    "verify_service_delivery", "get_uploaded_evidence", "search_policy"
})

ACCOUNT_DISPUTE_TOOLS = frozenset({
    "get_account_status", "get_uploaded_evidence", "search_policy"
})


def required_tools(dispute_type: DisputeType) -> frozenset[str]:
    if dispute_type is DisputeType.FALSELY_FROZEN_ACCOUNT:
        return ACCOUNT_DISPUTE_TOOLS
    return REQUIRED_TOOLS


def calculate_confidence(
    dispute_type: DisputeType,
    results: Mapping[str, ToolResult],
    analysis: DisputeAnalysis | None,
    *,
    citations_valid: bool,
) -> ConfidenceBreakdown:
    ledger = results.get("verify_ledger")
    risk = results.get("get_risk_evidence")
    account = results.get("get_account_status")
    delivery = results.get("verify_service_delivery")
    uploaded = results.get("get_uploaded_evidence")
    verified_bank_facts = bool(uploaded) and any(
        item.get("verified") is True for item in uploaded.data.get("items", [])
    )

    evidence = 0.0
    ledger_confirmation = 0.0
    if dispute_type is DisputeType.UNAUTHORIZED_PAYMENT and ledger:
        auth = ledger.data.get("authorization")
        evidence = 1.0 if auth in ("AUTHORIZED", "UNAUTHORIZED") else 0.35
        ledger_confirmation = evidence
    elif dispute_type is DisputeType.FALSELY_FLAGGED_PAYMENT and risk:
        status = risk.data.get("assessment_status")
        evidence = 1.0 if status in ("VALID", "INVALID") else 0.35
        ledger_confirmation = 1.0 if ledger and ledger.data.get("status") != "INCOMPLETE" else 0.5
    elif dispute_type is DisputeType.FALSELY_FROZEN_ACCOUNT and account:
        status = account.data.get("restriction_evidence_status")
        evidence = 1.0 if status in ("VALID", "INVALID") else 0.35
        ledger_confirmation = 1.0 if account.data.get("status") in ("ACTIVE", "RESTRICTED") else 0.5
    elif dispute_type is DisputeType.PROCESSING_ERROR and ledger:
        status = ledger.data.get("status")
        evidence = 1.0 if status in ("MATCH", "CONFIRMED_ERROR") else 0.35
        ledger_confirmation = evidence
    elif dispute_type is DisputeType.SERVICE_NOT_DELIVERED and delivery:
        status = delivery.data.get("status")
        verified = delivery.data.get("evidence_verified") is True
        evidence = 1.0 if verified and status in ("NOT_DELIVERED", "DELIVERED") else 0.35
        ledger_confirmation = (
            1.0 if ledger and ledger.data.get("status") != "INCOMPLETE" else 0.5
        )
    if verified_bank_facts and evidence < 1.0:
        evidence = 1.0

    policy = results.get("search_policy")
    policy_support = 1.0 if policy and policy.policy_ids else 0.0
    expected_tools = required_tools(dispute_type)
    tool_coverage = len(expected_tools.intersection(results)) / len(expected_tools)
    information_complete = tool_coverage if analysis and citations_valid else tool_coverage * 0.4
    total = (
        evidence * WEIGHTS["evidence"]
        + ledger_confirmation * WEIGHTS["ledger"]
        + policy_support * WEIGHTS["policy"]
        + information_complete * WEIGHTS["complete"]
    )
    return ConfidenceBreakdown(
        evidence_support=round(evidence, 4),
        ledger_confirmation=round(ledger_confirmation, 4),
        policy_support=round(policy_support, 4),
        information_complete=round(information_complete, 4),
        total=round(total, 4),
    )

