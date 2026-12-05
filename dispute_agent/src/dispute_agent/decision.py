from __future__ import annotations

from typing import Mapping

from dispute_agent.contracts import (
    Action,
    ConfidenceBreakdown,
    Decision,
    DisputeAnalysis,
    DisputeDecision,
    DisputeRequest,
    DisputeType,
    ToolResult,
)

AUTO_THRESHOLD = 0.85


def _has_verified_bank_facts(results: Mapping[str, ToolResult]) -> bool:
    uploaded = results.get("get_uploaded_evidence")
    return bool(uploaded) and any(
        item.get("verified") is True for item in uploaded.data.get("items", [])
    )


def _bank_fact_approval(
    request: DisputeRequest,
    kind: DisputeType,
    confidence: ConfidenceBreakdown,
    analysis: DisputeAnalysis,
    actions: tuple[Action, ...],
) -> DisputeDecision:
    if analysis.recommendation is not Decision.APPROVE:
        return _reject(
            request,
            kind,
            confidence,
            "verified bank facts do not establish the dispute under the applicable policy",
            analysis,
        )
    return DisputeDecision(
        dispute_id=request.dispute_id,
        dispute_type=kind,
        decision=Decision.APPROVE,
        actions=actions,
        confidence=confidence,
        reason="verified bank facts support the dispute: " + analysis.summary,
        evidence_ids=analysis.evidence_ids,
        policy_ids=analysis.policy_ids,
    )


def _reject(request, kind, confidence, reason, analysis) -> DisputeDecision:
    return DisputeDecision(
        dispute_id=request.dispute_id,
        dispute_type=kind,
        decision=Decision.REJECT,
        actions=(Action.REJECT_DISPUTE,),
        confidence=confidence,
        reason=reason,
        evidence_ids=analysis.evidence_ids if analysis else (),
        policy_ids=analysis.policy_ids if analysis else (),
    )


def decide(
    request: DisputeRequest,
    kind: DisputeType,
    results: Mapping[str, ToolResult],
    analysis: DisputeAnalysis | None,
    confidence: ConfidenceBreakdown,
    *,
    validation_errors: tuple[str, ...] = (),
    citations_valid: bool = True,
) -> DisputeDecision:
    if validation_errors:
        return DisputeDecision(
            dispute_id=request.dispute_id,
            dispute_type=kind,
            decision=Decision.REJECT,
            actions=(Action.REJECT_DISPUTE,),
            confidence=confidence,
            reason="; ".join(validation_errors),
        )
    if analysis is None or not citations_valid:
        return _reject(request, kind, confidence, "LLM report is missing or has invalid citations", analysis)
    if confidence.total < AUTO_THRESHOLD:
        return _reject(request, kind, confidence, "evidence is not complete enough for approval", analysis)

    evidence_ids, policy_ids = analysis.evidence_ids, analysis.policy_ids
    verified_bank_facts = _has_verified_bank_facts(results)
    decision: Decision
    actions: tuple[Action, ...]
    reason: str

    if kind is DisputeType.UNAUTHORIZED_PAYMENT:
        ledger = results["verify_ledger"].data
        payment = results["get_payment"].data
        if payment["status"] not in ("EXECUTED", "APPROVED"):
            return _reject(
                request,
                kind,
                confidence,
                "the payment did not execute, so no refund is due",
                analysis,
            )
        if ledger["authorization"] == "UNAUTHORIZED" and ledger["identity_verified"]:
            decision = Decision.APPROVE
            actions = (Action.APPROVE_DISPUTE, Action.REFUND_PAYMENT, Action.KEEP_FROZEN_PENDING_RECOVERY)
            reason = "internal authorization evidence confirms an unauthorized payment"
        elif ledger["authorization"] == "AUTHORIZED":
            decision = Decision.REJECT
            actions = (Action.REJECT_DISPUTE,)
            reason = "internal authorization evidence confirms the payment was authorized"
        else:
            if verified_bank_facts:
                return _bank_fact_approval(
                    request,
                    kind,
                    confidence,
                    analysis,
                    (Action.APPROVE_DISPUTE, Action.REFUND_PAYMENT, Action.KEEP_FROZEN_PENDING_RECOVERY),
                )
            return _reject(request, kind, confidence, "authorization evidence is unknown or conflicting", analysis)

    elif kind is DisputeType.FALSELY_FLAGGED_PAYMENT:
        risk = results["get_risk_evidence"].data
        payment = results["get_payment"].data
        if risk["assessment_status"] == "INVALID" and payment["status"] == "HELD":
            decision = Decision.APPROVE
            actions = (Action.APPROVE_DISPUTE, Action.CANCEL_HELD_PAYMENT, Action.ALLOW_RESUBMISSION)
            reason = "the original risk evidence is invalid; cancel the old attempt and allow resubmission"
        elif risk["assessment_status"] == "INVALID" and payment["status"] == "REJECTED":
            decision = Decision.APPROVE
            actions = (Action.APPROVE_DISPUTE, Action.ALLOW_RESUBMISSION)
            reason = "the rejected attempt used invalid risk evidence; allow a new submission"
        elif risk["assessment_status"] == "VALID":
            decision = Decision.REJECT
            actions = (Action.REJECT_DISPUTE,)
            reason = "the original risk evidence remains valid"
        else:
            if verified_bank_facts:
                return _bank_fact_approval(
                    request,
                    kind,
                    confidence,
                    analysis,
                    (Action.APPROVE_DISPUTE, Action.CANCEL_HELD_PAYMENT, Action.ALLOW_RESUBMISSION),
                )
            return _reject(request, kind, confidence, "risk analysis is incomplete", analysis)

    elif kind is DisputeType.FALSELY_FROZEN_ACCOUNT:
        account = results["get_account_status"].data
        if account["status"] != "RESTRICTED":
            decision = Decision.REJECT
            actions = (Action.REJECT_DISPUTE,)
            reason = "the account is not currently restricted"
        elif account["restriction_evidence_status"] == "INVALID":
            decision = Decision.APPROVE
            actions = (Action.APPROVE_DISPUTE, Action.UNFREEZE_ACCOUNT)
            reason = "evidence for the current account restriction is invalid or stale"
        elif account["restriction_evidence_status"] == "VALID":
            decision = Decision.REJECT
            actions = (Action.REJECT_DISPUTE, Action.KEEP_ACCOUNT_RESTRICTED)
            reason = "evidence for the current account restriction remains valid"
        else:
            if verified_bank_facts:
                return _bank_fact_approval(
                    request,
                    kind,
                    confidence,
                    analysis,
                    (Action.APPROVE_DISPUTE, Action.UNFREEZE_ACCOUNT),
                )
            return _reject(request, kind, confidence, "restriction evidence is missing or conflicting", analysis)

    elif kind is DisputeType.PROCESSING_ERROR:
        ledger = results["verify_ledger"].data
        if ledger["status"] == "CONFIRMED_ERROR":
            decision = Decision.APPROVE
            actions = (Action.APPROVE_DISPUTE, Action.CORRECT_LEDGER, Action.REFUND_PAYMENT)
            reason = "ledger reconciliation confirmed: " + (", ".join(ledger["issues"]) or "processing error")
        elif ledger["status"] == "MATCH":
            decision = Decision.REJECT
            actions = (Action.REJECT_DISPUTE,)
            reason = "ledger reconciliation found no processing error"
        else:
            if verified_bank_facts:
                return _bank_fact_approval(
                    request,
                    kind,
                    confidence,
                    analysis,
                    (Action.APPROVE_DISPUTE, Action.CORRECT_LEDGER, Action.REFUND_PAYMENT),
                )
            return _reject(request, kind, confidence, "ledger reconciliation is incomplete", analysis)

    else:
        delivery = results["verify_service_delivery"].data
        payment = results["get_payment"].data
        if payment["status"] not in ("EXECUTED", "APPROVED"):
            return _reject(
                request,
                kind,
                confidence,
                "the payment did not execute, so no service refund is due",
                analysis,
            )
        status = delivery["status"]
        verified = delivery["evidence_verified"]
        if status == "NOT_DELIVERED" and verified:
            decision = Decision.APPROVE
            actions = (Action.APPROVE_DISPUTE, Action.REFUND_PAYMENT)
            reason = "independently verified evidence confirms the service was not delivered"
        elif status == "DELIVERED" and verified:
            decision = Decision.REJECT
            actions = (Action.REJECT_DISPUTE,)
            reason = "independently verified evidence confirms the service was delivered"
        else:
            if verified_bank_facts:
                return _bank_fact_approval(
                    request,
                    kind,
                    confidence,
                    analysis,
                    (Action.APPROVE_DISPUTE, Action.REFUND_PAYMENT),
                )
            return _reject(
                request,
                kind,
                confidence,
                "service-delivery evidence is missing, unverified, or conflicting",
                analysis,
            )

    # The LLM is advisory. A disagreement with deterministic rules is escalated.
    if analysis.recommendation is not decision:
        return _reject(request, kind, confidence, "LLM recommendation conflicts with deterministic evidence", analysis)
    return DisputeDecision(
        dispute_id=request.dispute_id,
        dispute_type=kind,
        decision=decision,
        actions=actions,
        confidence=confidence,
        reason=reason,
        evidence_ids=evidence_ids,
        policy_ids=policy_ids,
    )
