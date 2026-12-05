from __future__ import annotations

import hashlib
import json
from typing import Any, Optional

from pydantic import BaseModel, ConfigDict, Field

from dispute_agent.contracts import (
    AccountSnapshot,
    CaseSnapshot,
    DeliverySnapshot,
    DisputeRequest,
    DisputeType,
    LedgerSnapshot,
    PaymentSnapshot,
    RiskSnapshot,
    UploadedEvidence,
)


class _HandoffModel(BaseModel):
    model_config = ConfigDict(extra="allow", frozen=True)


class TransactionHandoff(_HandoffModel):
    transaction_id: str
    sender_id: str
    receiver_id: str
    amount_cents: int = Field(gt=0)
    currency: str
    requested_at: Optional[str] = None


class RiskReportHandoff(_HandoffModel):
    decision: str
    rule_ids: list[str] = Field(default_factory=list)
    reason_codes: list[str] = Field(default_factory=list)
    risk_score: Optional[float] = None
    investigation: Optional[dict[str, Any]] = None


class DisputeHandoff(_HandoffModel):
    trace_id: str
    parent_span_id: Optional[str] = None
    transaction_id: str
    complainant_id: str
    complaint: str
    risk_report: RiskReportHandoff
    transaction: TransactionHandoff
    uploaded_evidence: list[dict[str, Any]] = Field(default_factory=list)


def _uploaded(items: list[dict[str, Any]]) -> tuple[UploadedEvidence, ...]:
    output = []
    for index, item in enumerate(items):
        digest = hashlib.sha256(json.dumps(item, sort_keys=True, default=str).encode()).hexdigest()[:12]
        output.append(UploadedEvidence(
            evidence_id=str(item.get("evidence_id") or f"upload-{index}-{digest}"),
            kind=str(item.get("kind") or "customer_upload"),
            description=str(item.get("description") or item.get("summary") or ""),
            verified=bool(item.get("verified", False)),
            metadata={k: v for k, v in item.items() if k not in {
                "evidence_id", "kind", "description", "summary", "verified"
            }},
        ))
    return tuple(output)


def request_from_handoff(
    payload: dict[str, Any],
    *,
    run_id: str,
    dispute_id: str,
    claimed_type: DisputeType | None = None,
) -> DisputeRequest:
    """Convert the existing RiskPaymentService handoff payload into agent input."""
    handoff = DisputeHandoff.model_validate(payload)
    if handoff.transaction_id != handoff.transaction.transaction_id:
        raise ValueError("handoff transaction IDs do not match")
    return DisputeRequest(
        dispute_id=dispute_id,
        run_id=run_id,
        payment_id=handoff.transaction_id,
        account_id=handoff.transaction.sender_id,
        complainant_id=handoff.complainant_id,
        complaint=handoff.complaint,
        claimed_type=claimed_type,
        uploaded_evidence=_uploaded(handoff.uploaded_evidence),
        trace_id=handoff.trace_id,
    )


def snapshot_from_handoff(
    payload: dict[str, Any],
    *,
    run_id: str,
    sender_account: AccountSnapshot,
    ledger: LedgerSnapshot,
    risk: RiskSnapshot,
    authorized_complainants: tuple[str, ...],
    delivery: DeliverySnapshot | None = None,
) -> CaseSnapshot:
    """Create the read-only case snapshot after upstream tools fetch missing facts.

    The current handoff does not contain account-restriction or authorization-log
    details, so those are explicit inputs rather than invented by the agent.
    """
    handoff = DisputeHandoff.model_validate(payload)
    tx = handoff.transaction
    receiver = AccountSnapshot(account_id=tx.receiver_id, owner_id=tx.receiver_id, status="ACTIVE")
    return CaseSnapshot(
        payment=PaymentSnapshot(
            run_id=run_id,
            payment_id=tx.transaction_id,
            sender_id=tx.sender_id,
            receiver_id=tx.receiver_id,
            amount_cents=tx.amount_cents,
            currency=tx.currency,
            status=handoff.risk_report.decision,
        ),
        accounts=(sender_account, receiver),
        ledger=ledger,
        risk=risk,
        delivery=delivery or DeliverySnapshot(),
        authorized_complainants=authorized_complainants,
    )

