"""Strict data contracts shared across AgentCircuit.

Rules enforced here:
- Money is integer cents (bools and floats are rejected).
- Timestamps are timezone-aware and normalised to UTC.
- Unknown fields are rejected (extra="forbid").
- Simulator ground-truth labels are never accepted as input.
"""

from __future__ import annotations

import hashlib
import json
import re
from datetime import datetime, timezone
from enum import Enum
from typing import Annotated, Any, Optional

from pydantic import (
    AfterValidator,
    BaseModel,
    PlainSerializer,
    ConfigDict,
    Field,
    StrictInt,
    field_validator,
    model_validator,
)

# Field names that only the simulator knows. They must never reach the
# risk pipeline as an input, even when nested.
SIMULATOR_LABEL_FIELDS = frozenset(
    {"is_malicious", "is_fraud", "ground_truth", "label", "malicious", "fraud_label"}
)

_ID_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_.:\-]{0,127}$")
_CURRENCY_RE = re.compile(r"^[A-Z]{3}$")


def _utc(value: datetime) -> datetime:
    if value.tzinfo is None or value.tzinfo.utcoffset(value) is None:
        raise ValueError("timestamp must be timezone-aware")
    return value.astimezone(timezone.utc)


def _identifier(value: str) -> str:
    if not _ID_RE.match(value):
        raise ValueError("identifier has invalid characters or length")
    return value


def _currency(value: str) -> str:
    if not _CURRENCY_RE.match(value):
        raise ValueError("currency must be a 3-letter upper-case ISO code")
    return value


UTCDateTime = Annotated[
    datetime,
    AfterValidator(_utc),
    PlainSerializer(lambda v: iso(v), return_type=str, when_used="json"),
]
Identifier = Annotated[str, AfterValidator(_identifier)]
Currency = Annotated[str, AfterValidator(_currency)]
Cents = Annotated[StrictInt, Field(ge=0)]
PositiveCents = Annotated[StrictInt, Field(gt=0)]


def utcnow() -> datetime:
    return datetime.now(timezone.utc)


def iso(value: datetime) -> str:
    """Fixed-width UTC ISO string, safe for lexicographic comparison."""
    return _utc(value).isoformat(timespec="microseconds")


class StrictModel(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True, str_strip_whitespace=False)

    @model_validator(mode="before")
    @classmethod
    def _reject_simulator_labels(cls, data: Any) -> Any:
        if isinstance(data, dict):
            leaked = SIMULATOR_LABEL_FIELDS.intersection(data.keys())
            if leaked:
                raise ValueError(f"simulator labels are not accepted: {sorted(leaked)}")
        return data


# --------------------------------------------------------------------------- enums


class Decision(str, Enum):
    APPROVED = "APPROVED"
    REJECTED = "REJECTED"
    HELD = "HELD"


class ExecutionStatus(str, Enum):
    EXECUTED = "EXECUTED"
    NOT_EXECUTED = "NOT_EXECUTED"


class AccountStatus(str, Enum):
    ACTIVE = "ACTIVE"
    RESTRICTED = "RESTRICTED"
    CLOSED = "CLOSED"


class ReviewAction(str, Enum):
    MAINTAIN_HOLD = "MAINTAIN_HOLD"
    REJECT = "REJECT"


class Role(str, Enum):
    AGENT = "agent"
    REVIEWER = "reviewer"
    ADMIN = "admin"
    WORKER = "worker"


class EvidenceSource(str, Enum):
    INTERNAL = "INTERNAL"  # deterministic recomputation over the ledger
    ML = "ML"  # advisory model output
    EXTERNAL = "EXTERNAL"  # public research
    REVIEWER = "REVIEWER"  # attested by a human reviewer
    MEMORY = "MEMORY"  # recalled from shared memory (Cognee); derived text, advisory


class EvidenceStatus(str, Enum):
    VERIFIED = "VERIFIED"
    UNVERIFIED = "UNVERIFIED"


# ----------------------------------------------------------------------- requests


class PaymentRequest(StrictModel):
    run_id: Identifier
    idempotency_key: Identifier
    trace_id: Optional[Identifier] = None
    sender_account_id: Identifier
    receiver_account_id: Identifier
    amount_cents: PositiveCents
    currency: Currency
    memo: Optional[Annotated[str, Field(max_length=280)]] = None
    requested_at: UTCDateTime

    @model_validator(mode="after")
    def _distinct_parties(self) -> "PaymentRequest":
        if self.sender_account_id == self.receiver_account_id:
            raise ValueError("sender and receiver must differ")
        return self

    def fingerprint(self) -> str:
        """Hash of the whole validated request, used to bind idempotency keys.

        trace_id is transport metadata, so it is excluded: a retry with a
        new trace must still replay the original decision.
        """
        payload = self.model_dump(mode="json", exclude={"trace_id"})
        blob = json.dumps(payload, sort_keys=True, separators=(",", ":"))
        return hashlib.sha256(blob.encode()).hexdigest()


# ------------------------------------------------------------------------ records


class Account(StrictModel):
    run_id: Identifier
    account_id: Identifier
    agent_id: Identifier
    currency: Currency
    balance_cents: Cents
    account_status: AccountStatus = AccountStatus.ACTIVE
    per_payment_limit_cents: Optional[Cents] = None
    daily_limit_cents: Optional[Cents] = None
    restriction_id: Optional[Identifier] = None


class Transfer(StrictModel):
    """A settled transaction. Only settled transactions enter the risk graph.

    Field names match the MongoDB index keys (data.transaction_id, data.sender_id,
    data.receiver_id, data.timestamp, data.idempotency_key).
    """

    run_id: Identifier
    transaction_id: Identifier
    idempotency_key: Identifier
    sender_id: Identifier
    receiver_id: Identifier
    amount_cents: PositiveCents
    currency: Currency
    timestamp: UTCDateTime


class RiskSignal(StrictModel):
    detector: str
    score: Annotated[float, Field(ge=0.0, le=1.0)]
    reason_code: str
    detail: str
    agent_ids: tuple[str, ...] = ()
    transfer_ids: tuple[str, ...] = ()


class RiskAssessment(StrictModel):
    score: Annotated[float, Field(ge=0.0, le=1.0)]
    complete: bool
    signals: tuple[RiskSignal, ...] = ()
    incomplete_reasons: tuple[str, ...] = ()
    hold: bool


class PaymentDecision(StrictModel):
    run_id: Identifier
    payment_id: Identifier
    idempotency_key: Identifier
    decision: Decision
    execution: ExecutionStatus
    rule_ids: tuple[str, ...] = ()
    reason_codes: tuple[str, ...] = ()
    reason: str
    risk_score: Optional[float] = None
    investigation_id: Optional[Identifier] = None
    transfer_id: Optional[Identifier] = None
    decided_at: UTCDateTime

    @model_validator(mode="after")
    def _consistent(self) -> "PaymentDecision":
        allowed = {
            Decision.APPROVED: ExecutionStatus.EXECUTED,
            Decision.REJECTED: ExecutionStatus.NOT_EXECUTED,
            Decision.HELD: ExecutionStatus.NOT_EXECUTED,
        }
        if allowed[self.decision] is not self.execution:
            raise ValueError(f"{self.decision.value} must be {allowed[self.decision].value}")
        if self.decision is Decision.HELD and not self.investigation_id:
            raise ValueError("HELD decisions require an investigation_id")
        if self.decision is Decision.APPROVED and not self.transfer_id:
            raise ValueError("APPROVED decisions require a transfer_id")
        return self


class Evidence(StrictModel):
    run_id: Identifier
    evidence_id: Identifier
    investigation_id: Optional[Identifier] = None
    source: EvidenceSource
    status: EvidenceStatus
    tool: str
    summary: str
    data: dict[str, Any] = Field(default_factory=dict)
    pattern: Optional[str] = None
    attests_restriction_id: Optional[Identifier] = None
    issued_at: UTCDateTime

    @field_validator("data")
    @classmethod
    def _no_labels_in_data(cls, value: dict[str, Any]) -> dict[str, Any]:
        leaked = SIMULATOR_LABEL_FIELDS.intersection(value.keys())
        if leaked:
            raise ValueError(f"simulator labels are not accepted: {sorted(leaked)}")
        return value

    @model_validator(mode="after")
    def _advisory_is_unverified(self) -> "Evidence":
        if self.source in (EvidenceSource.ML, EvidenceSource.EXTERNAL, EvidenceSource.MEMORY) and (
            self.status is not EvidenceStatus.UNVERIFIED
        ):
            raise ValueError("ML, external and memory evidence must be UNVERIFIED")
        return self
