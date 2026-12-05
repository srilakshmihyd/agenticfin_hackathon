"""Structured output an agent returns on each check-in.

One flat Action shape with nullable fields keeps the JSON schema strict-mode
friendly. Only the fields an action type needs are read; the rest are null.
"""

from __future__ import annotations

from typing import Annotated, Any, Literal, Optional

from pydantic import BaseModel, BeforeValidator, ConfigDict, Field, field_validator


def _clip(n: int):
    """Over-long text is cut, not rejected: a chatty agent should not lose its whole decision."""
    return BeforeValidator(lambda v: v[:n] if isinstance(v, str) else v)


Text160 = Annotated[Optional[str], _clip(160)]
Text600 = Annotated[Optional[str], _clip(600)]

ActionType = Literal[
    "offer_service",  # post an offer on the town board, or propose it directly to `target`
    "request_service",  # ask `target` to do `service` for `amount_cents` (ref: need id or offer id)
    "accept_request",  # provider accepts request `ref` -> creates a job
    "decline_request",  # provider declines / buyer withdraws request `ref`, or either side cancels job `ref`
    "deliver_service",  # provider marks job `ref` delivered
    "pay",  # pay `target` `amount_cents` (ref: job id, optional)
    "confirm_receipt",  # buyer confirms job `ref` was received (or provider acknowledges payment)
    "dispute",  # file a dispute with Harbor Mutual
]
Terms = Literal["upfront", "deposit_50", "on_delivery"]
DisputeCategory = Literal[
    "unauthorized_payment",  # "I did not make this payment"
    "payment_falsely_flagged",  # a legitimate payment was held or rejected
    "account_falsely_frozen",  # account restricted on wrong evidence
    "processing_error",  # duplicate, wrong amount/receiver, debited but not received
    "service_not_delivered",  # paid but cheated / scammed
]
Remedy = Literal["refund", "unfreeze_account", "correct_error", "review"]


class Action(BaseModel):
    model_config = ConfigDict(extra="ignore")

    type: ActionType
    target: Optional[str] = None
    ref: Optional[str] = None
    service: Text160 = None
    amount_cents: Optional[int] = None
    terms: Optional[Terms] = None
    hours: Optional[int] = None
    memo: Text160 = None
    dispute_category: Optional[DisputeCategory] = None
    transaction_id: Optional[str] = None
    dispute_description: Text600 = None
    remedy: Optional[Remedy] = None


class AgentDecision(BaseModel):
    model_config = ConfigDict(extra="ignore")

    actions: list[Action] = Field(default_factory=list)
    next_check_in_minutes: int = 120

    @field_validator("actions", mode="before")
    @classmethod
    def _at_most_three(cls, v: Any) -> Any:
        return v[:3] if isinstance(v, list) else v


def _nullable(t: str, **kw) -> dict:
    return {"type": [t, "null"], **kw}


def _enum_nullable(values: tuple[str, ...]) -> dict:
    return {"type": ["string", "null"], "enum": [*values, None]}


def _values(lit) -> tuple[str, ...]:
    return tuple(lit.__args__)


ACTION_SCHEMA: dict = {
    "type": "object",
    "additionalProperties": False,
    "properties": {
        "type": {"type": "string", "enum": list(_values(ActionType))},
        "target": _nullable("string"),
        "ref": _nullable("string"),
        "service": _nullable("string"),
        "amount_cents": _nullable("integer"),
        "terms": _enum_nullable(_values(Terms)),
        "hours": _nullable("integer"),
        "memo": _nullable("string"),
        "dispute_category": _enum_nullable(_values(DisputeCategory)),
        "transaction_id": _nullable("string"),
        "dispute_description": _nullable("string"),
        "remedy": _enum_nullable(_values(Remedy)),
    },
    "required": ["type", "target", "ref", "service", "amount_cents", "terms", "hours", "memo",
                 "dispute_category", "transaction_id", "dispute_description", "remedy"],
}

DECISION_SCHEMA: dict = {
    "type": "object",
    "additionalProperties": False,
    "properties": {
        "actions": {"type": "array", "items": ACTION_SCHEMA, "maxItems": 3},
        "next_check_in_minutes": {"type": "integer"},
    },
    "required": ["actions", "next_check_in_minutes"],
}

ACTION_GUIDE = """\
Reply with JSON only: {"actions": [...0-3 actions...], "next_check_in_minutes": N}.
Every action object has all fields; set unused ones to null. Money is integer cents ($12.50 = 1250).
`memo` (optional on any action, max 160 chars) is delivered to the other person as your message.
Action types and the fields they need:
- offer_service: service, amount_cents (price). Optional target (propose directly to one person).
- request_service: target (provider id), service, amount_cents (what you offer to pay; 0 = asking a
    favour or for a quote).
    Optional ref = your need id (N-...) or an offer id (O-...). Optional terms you'd like.
- accept_request: ref (R-... request id, never an O- offer id). Optional amount_cents (your final price, default theirs),
    terms (upfront | deposit_50 | on_delivery), hours (how long the work takes).
- decline_request: ref (R-... to decline/withdraw a request, or J-... to cancel a job). Optional memo.
- deliver_service: ref (J-... job id). Only once the job is ready. Optional memo.
- pay: target (agent id), amount_cents, memo. ref = job id (J-...) if it pays for a job.
- confirm_receipt: ref (J-... job id) - buyer confirms the work was received and the job is done.
- dispute: dispute_category, dispute_description (what happened, from your point of view), remedy
    (refund | unfreeze_account | correct_error | review). transaction_id (pay-...) when it is about a
    payment; ref = job id if it is about a job. Categories: unauthorized_payment (you did not make it),
    payment_falsely_flagged (your legit payment was held/rejected), account_falsely_frozen,
    processing_error (duplicate, wrong amount or receiver, paid but not received),
    service_not_delivered (you paid and were cheated).
Take up to 3 actions when there is something worth doing; return none only when you are genuinely
waiting on others. You look at your phone a handful of times a day, so do everything useful now.
next_check_in_minutes: when you would look again if nothing happens, usually 120-360 (news can
still reach you sooner)."""
