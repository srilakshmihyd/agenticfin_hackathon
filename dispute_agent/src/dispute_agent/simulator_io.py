from __future__ import annotations

from datetime import datetime, timezone
from enum import Enum
from typing import Any, Optional

from pydantic import AwareDatetime, Field, StrictInt, field_validator, model_validator

from dispute_agent.contracts import (
    AccountSnapshot,
    Action,
    CaseSnapshot,
    ConfidenceBreakdown,
    Decision,
    DeliverySnapshot,
    DisputeDecision,
    DisputeRequest,
    DisputeType,
    LedgerSnapshot,
    PaymentSnapshot,
    RiskSnapshot,
    StrictModel,
    UploadedEvidence,
)
from dispute_agent.store import ReadOnlyCaseStore
from dispute_agent.workflow import DisputeAgent


class PaymentStatus(str, Enum):
    EXECUTED = "EXECUTED"
    HELD = "HELD"
    REJECTED = "REJECTED"


class SimulatorPayment(StrictModel):
    payment_id: str
    sender_id: str
    receiver_id: str
    amount_cents: StrictInt = Field(gt=0)
    status: PaymentStatus

    @field_validator("sender_id", "receiver_id")
    @classmethod
    def _account_id(cls, value: str) -> str:
        if not value.startswith("acct-"):
            raise ValueError("agent account IDs must start with 'acct-'")
        return value


class SimulatorAccount(StrictModel):
    account_id: str
    status: str
    restriction_reason: str = ""
    # Whether the evidence behind the current restriction was verified by the bank.
    restriction_evidence_status: str = "UNKNOWN"  # VALID | INVALID | UNKNOWN

    @field_validator("account_id")
    @classmethod
    def _account_id(cls, value: str) -> str:
        if not value.startswith("acct-"):
            raise ValueError("agent account IDs must start with 'acct-'")
        return value


class SimulatorLedger(StrictModel):
    """Bank reconciliation of the cited payment (observed facts, optional)."""

    status: str = "INCOMPLETE"  # MATCH | CONFIRMED_ERROR | INCOMPLETE
    authorization: str = "UNKNOWN"  # AUTHORIZED | UNAUTHORIZED | UNKNOWN | CONFLICTING
    identity_verified: bool = False
    issues: tuple[str, ...] = ()
    detail: str = ""


class SimulatorRisk(StrictModel):
    """Outcome of the risk service's own review of the cited payment (optional)."""

    assessment_status: str = "INCOMPLETE"  # VALID | INVALID | INCOMPLETE
    risk_score: float = Field(default=0.0, ge=0.0, le=1.0)
    verified_patterns: tuple[str, ...] = ()
    detail: str = ""


class SimulatorDelivery(StrictModel):
    """Delivery record for the job the payment was for (optional)."""

    status: str = "INCOMPLETE"  # NOT_DELIVERED | DELIVERED | INCOMPLETE | CONFLICTING
    evidence_verified: bool = False
    promised_by: Optional[str] = None
    delivered_at: Optional[str] = None
    detail: str = ""


class SimulatorEvidence(StrictModel):
    evidence_id: str
    kind: str
    description: str


class SimulatorDisputeInput(StrictModel):
    dispute_id: str
    run_id: str
    filed_at: AwareDatetime
    complainant_id: str
    dispute_type: DisputeType
    complaint: str = Field(min_length=1, max_length=2_000)
    payment: Optional[SimulatorPayment] = None
    account: SimulatorAccount
    evidence: tuple[SimulatorEvidence, ...] = ()
    # Optional structured facts. When present they feed the case snapshot the decision
    # engine reads; when absent the snapshot stays INCOMPLETE/UNKNOWN as before.
    ledger: Optional[SimulatorLedger] = None
    risk: Optional[SimulatorRisk] = None
    delivery: Optional[SimulatorDelivery] = None

    @field_validator("complainant_id")
    @classmethod
    def _complainant_id(cls, value: str) -> str:
        if not value.startswith("acct-"):
            raise ValueError("complainant_id must start with 'acct-'")
        return value

    @model_validator(mode="after")
    def _payment_scope(self) -> "SimulatorDisputeInput":
        if self.payment is None and self.dispute_type is not DisputeType.FALSELY_FROZEN_ACCOUNT:
            raise ValueError("payment may be null only for an account-freeze dispute")
        return self


class SimulatorActionType(str, Enum):
    REFUND_PAYMENT = "REFUND_PAYMENT"
    UNFREEZE_ACCOUNT = "UNFREEZE_ACCOUNT"
    CANCEL_HELD_PAYMENT = "CANCEL_HELD_PAYMENT"
    ALLOW_RESUBMISSION = "ALLOW_RESUBMISSION"


PUBLIC_ACTION_MAP = {
    Action.REFUND_PAYMENT: SimulatorActionType.REFUND_PAYMENT,
    Action.UNFREEZE_ACCOUNT: SimulatorActionType.UNFREEZE_ACCOUNT,
    Action.CANCEL_HELD_PAYMENT: SimulatorActionType.CANCEL_HELD_PAYMENT,
    Action.ALLOW_RESUBMISSION: SimulatorActionType.ALLOW_RESUBMISSION,
}

# These internal markers intentionally produce no additional simulator command.
# CORRECT_LEDGER is fulfilled by its paired REFUND_PAYMENT reversal; KEEP actions
# preserve existing state; decision markers are represented by the decision field.
NON_PUBLIC_INTERNAL_ACTIONS = frozenset({
    Action.APPROVE_DISPUTE,
    Action.REJECT_DISPUTE,
    Action.CORRECT_LEDGER,
    Action.KEEP_ACCOUNT_RESTRICTED,
    Action.KEEP_FROZEN_PENDING_RECOVERY,
})


class SimulatorAction(StrictModel):
    type: SimulatorActionType
    amount_cents: Optional[StrictInt] = Field(default=None, gt=0)

    @model_validator(mode="after")
    def _refund_amount(self) -> "SimulatorAction":
        if self.type is SimulatorActionType.REFUND_PAYMENT and self.amount_cents is None:
            raise ValueError("REFUND_PAYMENT requires amount_cents")
        if self.type is not SimulatorActionType.REFUND_PAYMENT and self.amount_cents is not None:
            raise ValueError("amount_cents is allowed only for REFUND_PAYMENT")
        return self


class SimulatorDisputeOutput(StrictModel):
    dispute_id: str
    decision: Decision
    actions: tuple[SimulatorAction, ...]
    reason: str
    decided_at: AwareDatetime
    confidence: Optional[ConfidenceBreakdown] = None
    evidence_ids: Optional[tuple[str, ...]] = None
    policy_ids: Optional[tuple[str, ...]] = None

    @model_validator(mode="after")
    def _decision_actions(self) -> "SimulatorDisputeOutput":
        if self.decision is Decision.REJECT and self.actions:
            raise ValueError("rejected disputes must have an empty action list")
        action_types = [action.type for action in self.actions]
        if len(action_types) != len(set(action_types)):
            raise ValueError("duplicate action types are not allowed")
        return self


def to_agent_inputs(
    message: SimulatorDisputeInput,
) -> tuple[DisputeRequest, CaseSnapshot, ReadOnlyCaseStore]:
    """Convert the single simulator message into the agent's private evidence objects."""
    payment = None
    if message.payment is not None:
        payment = PaymentSnapshot(
            run_id=message.run_id,
            payment_id=message.payment.payment_id,
            sender_id=message.payment.sender_id,
            receiver_id=message.payment.receiver_id,
            amount_cents=message.payment.amount_cents,
            currency="USD",
            status=message.payment.status.value,
        )
    account = AccountSnapshot(
        account_id=message.account.account_id,
        owner_id=message.complainant_id,
        status=message.account.status,
        restriction_evidence_status=message.account.restriction_evidence_status,
        restriction_reason=message.account.restriction_reason,
    )
    evidence = tuple(
        UploadedEvidence(
            evidence_id=item.evidence_id,
            kind=item.kind,
            description=item.description,
            verified=True,
            metadata={"source": "simulator_bank_fact"},
        )
        for item in message.evidence
    )
    request = DisputeRequest(
        dispute_id=message.dispute_id,
        run_id=message.run_id,
        payment_id=payment.payment_id if payment else None,
        account_id=account.account_id,
        complainant_id=message.complainant_id,
        complaint=message.complaint,
        claimed_type=message.dispute_type,
        uploaded_evidence=evidence,
        trace_id=message.dispute_id,
    )
    snapshot = CaseSnapshot(
        payment=payment,
        accounts=(account,),
        ledger=LedgerSnapshot(**message.ledger.model_dump()) if message.ledger else LedgerSnapshot(),
        risk=RiskSnapshot(**message.risk.model_dump()) if message.risk else RiskSnapshot(),
        delivery=DeliverySnapshot(**message.delivery.model_dump()) if message.delivery else DeliverySnapshot(),
        authorized_complainants=(message.complainant_id,),
    )
    return request, snapshot, ReadOnlyCaseStore(snapshot, run_id=message.run_id)


def to_simulator_output(
    message: SimulatorDisputeInput,
    decision: DisputeDecision,
    *,
    decided_at: datetime | None = None,
    include_diagnostics: bool = True,
) -> SimulatorDisputeOutput:
    actions: list[SimulatorAction] = []
    for action in decision.actions:
        public_type = PUBLIC_ACTION_MAP.get(action)
        if public_type is None:
            continue
        if public_type is SimulatorActionType.REFUND_PAYMENT:
            if message.payment is None:
                raise ValueError("REFUND_PAYMENT cannot be emitted without a payment")
            actions.append(SimulatorAction(
                type=SimulatorActionType.REFUND_PAYMENT,
                amount_cents=message.payment.amount_cents,
            ))
        else:
            actions.append(SimulatorAction(type=public_type))
    timestamp = decided_at or datetime.now(timezone.utc)
    if timestamp.tzinfo is None:
        raise ValueError("decided_at must include a timezone")
    return SimulatorDisputeOutput(
        dispute_id=message.dispute_id,
        decision=decision.decision,
        actions=tuple(actions),
        reason=decision.reason,
        decided_at=timestamp,
        confidence=decision.confidence if include_diagnostics else None,
        evidence_ids=decision.evidence_ids if include_diagnostics else None,
        policy_ids=decision.policy_ids if include_diagnostics else None,
    )


def process_simulator_message(
    payload: SimulatorDisputeInput | dict[str, Any],
    *,
    production: bool = True,
    decided_at: datetime | None = None,
    include_diagnostics: bool = True,
    apply_mongo_actions: bool | None = None,
    mongo_executor: Any | None = None,
) -> SimulatorDisputeOutput:
    """Process one simulator message and return the simulator-facing output contract."""
    message = (
        payload if isinstance(payload, SimulatorDisputeInput)
        else SimulatorDisputeInput.model_validate(payload)
    )
    request, _, store = to_agent_inputs(message)
    agent = DisputeAgent.production(store) if production else DisputeAgent.simulated(store)
    decision = agent.run(request)
    output = to_simulator_output(
        message,
        decision,
        decided_at=decided_at,
        include_diagnostics=include_diagnostics,
    )
    if apply_mongo_actions is None:
        from dispute_agent.mongo_actions import mongo_writes_enabled

        apply_mongo_actions = production and mongo_writes_enabled()
    if apply_mongo_actions:
        if mongo_executor is None:
            from dispute_agent.mongo_actions import MongoActionExecutor

            mongo_executor = MongoActionExecutor.from_env()
        mongo_executor.apply(message, output)
    return output
