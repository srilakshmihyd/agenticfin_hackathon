from __future__ import annotations

from enum import Enum
from typing import Any, Optional

from pydantic import BaseModel, ConfigDict, Field, StrictInt, model_validator


class StrictModel(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)


class DisputeType(str, Enum):
    UNAUTHORIZED_PAYMENT = "UNAUTHORIZED_PAYMENT"
    FALSELY_FLAGGED_PAYMENT = "FALSELY_FLAGGED_PAYMENT"
    FALSELY_FROZEN_ACCOUNT = "FALSELY_FROZEN_ACCOUNT"
    PROCESSING_ERROR = "PROCESSING_ERROR"
    SERVICE_NOT_DELIVERED = "SERVICE_NOT_DELIVERED"


class Decision(str, Enum):
    APPROVE = "APPROVE"
    REJECT = "REJECT"


class Action(str, Enum):
    APPROVE_DISPUTE = "APPROVE_DISPUTE"
    REJECT_DISPUTE = "REJECT_DISPUTE"
    REFUND_PAYMENT = "REFUND_PAYMENT"
    CORRECT_LEDGER = "CORRECT_LEDGER"
    UNFREEZE_ACCOUNT = "UNFREEZE_ACCOUNT"
    KEEP_ACCOUNT_RESTRICTED = "KEEP_ACCOUNT_RESTRICTED"
    KEEP_FROZEN_PENDING_RECOVERY = "KEEP_FROZEN_PENDING_RECOVERY"
    CANCEL_HELD_PAYMENT = "CANCEL_HELD_PAYMENT"
    ALLOW_RESUBMISSION = "ALLOW_RESUBMISSION"


class UploadedEvidence(StrictModel):
    evidence_id: str
    kind: str
    description: str = ""
    verified: bool = False
    metadata: dict[str, Any] = Field(default_factory=dict)


class DisputeRequest(StrictModel):
    dispute_id: str
    run_id: str
    payment_id: Optional[str] = None
    account_id: Optional[str] = None
    complainant_id: str
    complaint: str = Field(min_length=1, max_length=2_000)
    claimed_type: Optional[DisputeType] = None
    uploaded_evidence: tuple[UploadedEvidence, ...] = ()
    trace_id: Optional[str] = None

    @model_validator(mode="after")
    def _has_case_target(self) -> "DisputeRequest":
        if not self.payment_id and not self.account_id:
            raise ValueError("payment_id or account_id is required")
        return self


class PaymentSnapshot(StrictModel):
    run_id: str
    payment_id: str
    sender_id: str
    receiver_id: str
    amount_cents: StrictInt = Field(gt=0)
    currency: str
    status: str


class AccountSnapshot(StrictModel):
    account_id: str
    owner_id: str
    status: str
    restriction_id: Optional[str] = None
    restriction_evidence_status: str = "UNKNOWN"  # VALID | INVALID | UNKNOWN
    restriction_reason: str = ""


class LedgerSnapshot(StrictModel):
    status: str = "INCOMPLETE"  # MATCH | CONFIRMED_ERROR | INCOMPLETE
    authorization: str = "UNKNOWN"  # AUTHORIZED | UNAUTHORIZED | UNKNOWN | CONFLICTING
    identity_verified: bool = False
    issues: tuple[str, ...] = ()
    detail: str = ""


class RiskSnapshot(StrictModel):
    assessment_status: str = "INCOMPLETE"  # VALID | INVALID | INCOMPLETE
    risk_score: float = Field(default=0.0, ge=0.0, le=1.0)
    verified_patterns: tuple[str, ...] = ()
    detail: str = ""


class DeliverySnapshot(StrictModel):
    status: str = "INCOMPLETE"  # NOT_DELIVERED | DELIVERED | INCOMPLETE | CONFLICTING
    evidence_verified: bool = False
    promised_by: Optional[str] = None
    delivered_at: Optional[str] = None
    detail: str = ""


class CaseSnapshot(StrictModel):
    payment: Optional[PaymentSnapshot] = None
    accounts: tuple[AccountSnapshot, ...]
    ledger: LedgerSnapshot
    risk: RiskSnapshot
    delivery: DeliverySnapshot = Field(default_factory=DeliverySnapshot)
    authorized_complainants: tuple[str, ...]


class ToolCall(StrictModel):
    call_id: str
    name: str
    arguments: dict[str, Any]


class ToolResult(StrictModel):
    tool: str
    data: dict[str, Any]
    evidence_ids: tuple[str, ...] = ()
    policy_ids: tuple[str, ...] = ()


class DisputeAnalysis(StrictModel):
    dispute_type: DisputeType
    summary: str
    facts: tuple[str, ...]
    evidence_ids: tuple[str, ...]
    policy_ids: tuple[str, ...]
    recommendation: Decision


class ConfidenceBreakdown(StrictModel):
    evidence_support: float = Field(ge=0.0, le=1.0)
    ledger_confirmation: float = Field(ge=0.0, le=1.0)
    policy_support: float = Field(ge=0.0, le=1.0)
    information_complete: float = Field(ge=0.0, le=1.0)
    total: float = Field(ge=0.0, le=1.0)


class DisputeDecision(StrictModel):
    dispute_id: str
    dispute_type: DisputeType
    decision: Decision
    actions: tuple[Action, ...]
    confidence: ConfidenceBreakdown
    reason: str
    evidence_ids: tuple[str, ...] = ()
    policy_ids: tuple[str, ...] = ()

    @model_validator(mode="after")
    def _consistent(self) -> "DisputeDecision":
        if self.decision is Decision.APPROVE and Action.APPROVE_DISPUTE not in self.actions:
            raise ValueError("approved disputes require APPROVE_DISPUTE")
        if self.decision is Decision.REJECT and Action.REJECT_DISPUTE not in self.actions:
            raise ValueError("rejected disputes require REJECT_DISPUTE")
        return self
