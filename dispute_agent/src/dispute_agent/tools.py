from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from typing import Any, Callable

from pydantic import BaseModel, ConfigDict, ValidationError, create_model

from dispute_agent.contracts import DisputeRequest, DisputeType, ToolResult
from dispute_agent.policy import PolicyRetriever
from dispute_agent.store import CaseNotFound, ReadOnlyCaseStore


class ToolError(RuntimeError):
    pass


@dataclass(frozen=True)
class ToolContext:
    request: DisputeRequest
    store: ReadOnlyCaseStore
    policies: PolicyRetriever


def _evidence_id(request: DisputeRequest, tool: str, data: dict[str, Any]) -> str:
    digest = hashlib.sha256(json.dumps(data, sort_keys=True).encode()).hexdigest()[:12]
    return f"ev-{request.dispute_id}-{tool}-{digest}"


def get_payment(ctx: ToolContext, *, payment_id: str) -> ToolResult:
    if payment_id != ctx.request.payment_id:
        raise ToolError("payment is outside this dispute")
    data = ctx.store.payment(ctx.request.run_id, payment_id).model_dump(mode="json")
    return ToolResult(tool="get_payment", data=data, evidence_ids=(_evidence_id(ctx.request, "payment", data),))


def get_account_status(ctx: ToolContext, *, account_id: str) -> ToolResult:
    if account_id != ctx.request.account_id:
        raise ToolError("account is outside this dispute")
    data = ctx.store.account_by_id(ctx.request.run_id, account_id).model_dump(mode="json")
    return ToolResult(tool="get_account_status", data=data,
                      evidence_ids=(_evidence_id(ctx.request, "account", data),))


def verify_ledger(ctx: ToolContext, *, payment_id: str) -> ToolResult:
    if payment_id != ctx.request.payment_id:
        raise ToolError("payment is outside this dispute")
    data = ctx.store.ledger(ctx.request.run_id, payment_id).model_dump(mode="json")
    return ToolResult(tool="verify_ledger", data=data, evidence_ids=(_evidence_id(ctx.request, "ledger", data),))


def get_risk_evidence(ctx: ToolContext, *, payment_id: str) -> ToolResult:
    if payment_id != ctx.request.payment_id:
        raise ToolError("payment is outside this dispute")
    data = ctx.store.risk(ctx.request.run_id, payment_id).model_dump(mode="json")
    return ToolResult(tool="get_risk_evidence", data=data,
                      evidence_ids=(_evidence_id(ctx.request, "risk", data),))


def verify_service_delivery(ctx: ToolContext, *, payment_id: str) -> ToolResult:
    if payment_id != ctx.request.payment_id:
        raise ToolError("payment is outside this dispute")
    data = ctx.store.delivery(ctx.request.run_id, payment_id).model_dump(mode="json")
    return ToolResult(
        tool="verify_service_delivery",
        data=data,
        evidence_ids=(_evidence_id(ctx.request, "delivery", data),),
    )


def get_uploaded_evidence(ctx: ToolContext, *, dispute_id: str) -> ToolResult:
    if dispute_id != ctx.request.dispute_id:
        raise ToolError("evidence is outside this dispute")
    items = [item.model_dump(mode="json") for item in ctx.request.uploaded_evidence]
    return ToolResult(
        tool="get_uploaded_evidence",
        data={
            "items": items,
            "note": "verified=true identifies a bank-held fact; other evidence is unverified",
        },
        evidence_ids=tuple(item.evidence_id for item in ctx.request.uploaded_evidence),
    )


def search_policy(ctx: ToolContext, *, dispute_type: str) -> ToolResult:
    try:
        kind = DisputeType(dispute_type)
    except ValueError as exc:
        raise ToolError("unknown dispute type") from exc
    hits = ctx.policies.search(kind, ctx.request.complaint)
    data = {"provider": ctx.policies.name, "policies": [hit.__dict__ for hit in hits]}
    return ToolResult(tool="search_policy", data=data, policy_ids=tuple(hit.policy_id for hit in hits))


FUNCTIONS: dict[str, Callable[..., ToolResult]] = {
    "get_payment": get_payment,
    "get_account_status": get_account_status,
    "verify_ledger": verify_ledger,
    "get_risk_evidence": get_risk_evidence,
    "verify_service_delivery": verify_service_delivery,
    "get_uploaded_evidence": get_uploaded_evidence,
    "search_policy": search_policy,
}


TOOL_SCHEMAS = [
    {
        "type": "function",
        "function": {
            "name": name,
            "description": description,
            "parameters": {
                "type": "object",
                "properties": {
                    param: {"type": "string"},
                },
                "required": [param],
                "additionalProperties": False,
            },
        },
    }
    for name, description, param in (
        ("get_payment", "Get the disputed payment record.", "payment_id"),
        ("get_account_status", "Get the disputed account and current restriction.", "account_id"),
        ("verify_ledger", "Reconcile authorization and ledger records.", "payment_id"),
        ("get_risk_evidence", "Get deterministic risk evidence for the payment.", "payment_id"),
        ("verify_service_delivery", "Get independently verified service-delivery evidence.", "payment_id"),
        ("get_uploaded_evidence", "Get facts supplied with this dispute.", "dispute_id"),
        ("search_policy", "Search Cognee for applicable dispute policies.", "dispute_type"),
    )
]


class ToolRegistry:
    def __init__(self) -> None:
        strict = ConfigDict(extra="forbid")
        self._models: dict[str, type[BaseModel]] = {
            "get_payment": create_model("GetPaymentArgs", __config__=strict, payment_id=(str, ...)),
            "get_account_status": create_model("GetAccountArgs", __config__=strict, account_id=(str, ...)),
            "verify_ledger": create_model("VerifyLedgerArgs", __config__=strict, payment_id=(str, ...)),
            "get_risk_evidence": create_model("GetRiskArgs", __config__=strict, payment_id=(str, ...)),
            "verify_service_delivery": create_model(
                "VerifyServiceDeliveryArgs", __config__=strict, payment_id=(str, ...)
            ),
            "get_uploaded_evidence": create_model("GetUploadedArgs", __config__=strict, dispute_id=(str, ...)),
            "search_policy": create_model("SearchPolicyArgs", __config__=strict, dispute_type=(str, ...)),
        }

    def schemas(self) -> list[dict[str, Any]]:
        return TOOL_SCHEMAS

    def call(self, ctx: ToolContext, name: str, arguments: Any) -> ToolResult:
        if name not in FUNCTIONS:
            raise ToolError(f"unknown tool {name!r}")
        try:
            args = self._models[name].model_validate(arguments).model_dump()
            return FUNCTIONS[name](ctx, **args)
        except ValidationError as exc:
            raise ToolError(f"invalid arguments for {name}") from exc
        except CaseNotFound as exc:
            raise ToolError(str(exc)) from exc
