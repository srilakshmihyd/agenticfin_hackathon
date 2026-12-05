"""Disputes: the request the simulator sends and the response it expects from the dispute agent.

Request (simulator -> dispute agent)
  {dispute_id, run_id, filed_at, complainant_id, dispute_type, complaint,
   payment: {payment_id, sender_id, receiver_id, amount_cents, status} | null (frozen-account only),
   account: {account_id, status, restriction_reason},
   evidence: [{evidence_id, kind, description}]}
  This is the dispute team's contract (dispute_agent/SIMULATOR_CONTRACT.md); extra fields are refused.
  dispute_type: UNAUTHORIZED_PAYMENT | FALSELY_FLAGGED_PAYMENT | FALSELY_FROZEN_ACCOUNT |
                PROCESSING_ERROR | SERVICE_NOT_DELIVERED
  payment.status: EXECUTED | HELD | REJECTED
  evidence holds facts the bank can observe, never ground truth.

Response (dispute agent -> simulator)
  {dispute_id, decision: APPROVE | REJECT,
   actions: [{type: REFUND_PAYMENT, amount_cents} | {type: UNFREEZE_ACCOUNT} |
             {type: CANCEL_HELD_PAYMENT} | {type: ALLOW_RESUBMISSION}],
   reason, decided_at}

Disputes are decided by the dispute team's agent (dispute_agent/), through
`DisputeAgentBackend`. `decide(request)` is async: the simulator starts it when the
dispute is filed and keeps running; the decision is applied at the dispute's due
time in simulated time (the run only waits if it is not ready by then).
"""

from __future__ import annotations

import asyncio
import random
from datetime import timedelta
from typing import Any, Protocol

DISPUTE_TYPES = {
    "unauthorized_payment": "UNAUTHORIZED_PAYMENT",
    "payment_falsely_flagged": "FALSELY_FLAGGED_PAYMENT",
    "account_falsely_frozen": "FALSELY_FROZEN_ACCOUNT",
    "processing_error": "PROCESSING_ERROR",
    "service_not_delivered": "SERVICE_NOT_DELIVERED",
}
DECISIONS = ("APPROVE", "REJECT")
ACTION_TYPES = ("REFUND_PAYMENT", "UNFREEZE_ACCOUNT", "CANCEL_HELD_PAYMENT", "ALLOW_RESUBMISSION")


class DisputeBackend(Protocol):
    name: str

    async def decide(self, request: dict[str, Any]) -> dict[str, Any]: ...


def validate_response(resp: dict[str, Any], dispute_id: str) -> dict[str, Any]:
    if resp.get("dispute_id") != dispute_id:
        raise ValueError(f"response is for {resp.get('dispute_id')!r}, expected {dispute_id!r}")
    if resp.get("decision") not in DECISIONS:
        raise ValueError(f"decision must be one of {DECISIONS}")
    for a in resp.get("actions") or []:
        if a.get("type") not in ACTION_TYPES:
            raise ValueError(f"unknown action {a.get('type')!r}")
        if a["type"] == "REFUND_PAYMENT" and not (isinstance(a.get("amount_cents"), int) and a["amount_cents"] > 0):
            raise ValueError("REFUND_PAYMENT needs a positive integer amount_cents")
    return resp


class DisputeAgentBackend:
    """The dispute team's agent (dispute_agent/) behind the same async interface.

    Their entry point is synchronous and may wait on Qwen, so it runs in a worker
    thread: the town keeps going while it decides. Their own MongoDB writes are
    always off here, because the simulator applies the actions itself (through the
    risk service); applying them in both places would refund twice.

    live=True  -> Qwen through OpenRouter + Cognee (DISPUTE_LLM_*, COGNEE_* in .env)
    live=False -> their offline stand-ins, no network
    """

    def __init__(self, live: bool = True) -> None:
        self.live = live
        self.name = "dispute_agent" if live else "dispute_agent_offline"
        try:
            from dispute_agent import process_simulator_message  # installed package
        except ImportError:  # running from the repo without installing it
            import sys
            from pathlib import Path

            sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "dispute_agent" / "src"))
            from dispute_agent import process_simulator_message
        self._process = process_simulator_message

    def _decide_sync(self, request: dict[str, Any]) -> dict[str, Any]:
        out = self._process(request, production=self.live, apply_mongo_actions=False)
        return out.model_dump(mode="json", exclude_none=True)

    async def decide(self, request: dict[str, Any]) -> dict[str, Any]:
        return await asyncio.to_thread(self._decide_sync, request)


def due_after(rng: random.Random) -> timedelta:
    """When a decision lands, in simulated time, after filing."""
    return timedelta(hours=rng.uniform(2.0, 6.0))
