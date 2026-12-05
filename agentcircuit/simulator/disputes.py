"""Disputes: the request the simulator sends, the response it expects, and a stub decider.

Request (simulator -> dispute agent)
  {dispute_id, run_id, filed_at, complainant_id, dispute_type, complaint,
   payment: {payment_id, sender_id, receiver_id, amount_cents, status} | null,
   account: {account_id, status, restriction_reason},
   evidence: [{evidence_id, kind, description}]}
  dispute_type: UNAUTHORIZED_PAYMENT | FALSELY_FLAGGED_PAYMENT | FALSELY_FROZEN_ACCOUNT |
                PROCESSING_ERROR | SERVICE_NOT_DELIVERED (the last is pending the dispute team)
  payment.status: EXECUTED | HELD | REJECTED
  evidence holds facts the bank can observe, never ground truth.

Response (dispute agent -> simulator)
  {dispute_id, decision: APPROVE | REJECT,
   actions: [{type: REFUND_PAYMENT, amount_cents} | {type: UNFREEZE_ACCOUNT} |
             {type: CANCEL_HELD_PAYMENT} | {type: ALLOW_RESUBMISSION}],
   reason, decided_at}

`DisputeBackend.decide(request)` is async: the simulator starts it when the
dispute is filed and keeps running; the decision is applied at the dispute's
due time in simulated time (the run only waits if it is not ready by then).
"""

from __future__ import annotations

import asyncio
import random
from datetime import datetime, timedelta, timezone
from typing import Any, Optional, Protocol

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


class DeskView(Protocol):
    """Read-only facts the stub may use (implemented by the engine). No ground truth."""

    def payment(self, payment_id: str) -> Optional[dict[str, Any]]: ...

    def job(self, job_id: str) -> Optional[dict[str, Any]]: ...

    def account_status(self, agent_id: str) -> str: ...

    def related_before(self, a: str, b: str, before: datetime) -> bool: ...

    def duplicates_of(self, payment_id: str) -> list[str]: ...

    def standing(self, agent_id: str) -> dict[str, int]: ...

    def now_time(self) -> datetime: ...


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


def _agent(account_id: Optional[str]) -> Optional[str]:
    return account_id[5:] if account_id and account_id.startswith("acct-") else account_id


class StubDisputeResolver:
    """Placeholder for the dispute agent. Simple rules over observable facts.
    Takes `latency_s` of real time per decision, like a slow model call."""

    name = "dispute_stub"

    def __init__(self, view: DeskView, latency_s: float = 20.0) -> None:
        self.view, self.latency_s = view, latency_s

    async def decide(self, request: dict[str, Any]) -> dict[str, Any]:
        if self.latency_s > 0:
            await asyncio.sleep(self.latency_s)
        decision, actions, reason = self.rules(request)
        return {"dispute_id": request["dispute_id"], "decision": decision, "actions": actions, "reason": reason,
                "decided_at": datetime.now(timezone.utc).isoformat()}

    # ------------------------------------------------------------------ rules

    def rules(self, req: dict[str, Any]) -> tuple[str, list[dict[str, Any]], str]:
        kind = req["dispute_type"]
        me = _agent(req["complainant_id"])
        pay = self.view.payment(req["payment"]["payment_id"]) if req.get("payment") else None
        job_id = req.get("job_id") or (pay or {}).get("job_id")
        job = self.view.job(job_id) if job_id else None

        if kind == "FALSELY_FROZEN_ACCOUNT":
            if self.view.account_status(me) != "RESTRICTED":
                return "REJECT", [], "The account is not restricted."
            s = self.view.standing(me)
            if s["jobs_completed"] + s["jobs_bought"] >= 2 and s["upheld_against"] == 0:
                return "APPROVE", [{"type": "UNFREEZE_ACCOUNT"}], "Established trading history and no upheld complaints."
            return "REJECT", [], "Not enough legitimate trading history to lift the restriction."

        if kind == "SERVICE_NOT_DELIVERED":
            if job is None or job["buyer"] != me:
                return "REJECT", [], "No job on record where the complainant is the buyer."
            if job["paid_cents"] <= 0:
                return "REJECT", [], "Nothing was paid on this job."
            if job["status"] in ("delivered", "completed"):
                return "REJECT", [], "The provider marked the job delivered."
            if self.view.now_time() < datetime.fromisoformat(job["ready_at"]) + timedelta(hours=2):
                return "REJECT", [], "The job is not overdue yet."
            return "APPROVE", [{"type": "REFUND_PAYMENT", "amount_cents": job["paid_cents"]}], \
                "Paid job is overdue and undelivered."

        if pay is None:
            return "REJECT", [], "No payment was cited."
        if me not in (pay["sender"], pay["receiver"]):
            return "REJECT", [], "The complainant is not a party to this payment."
        at = datetime.fromisoformat(pay["at"])

        if kind == "UNAUTHORIZED_PAYMENT":
            if pay["sender"] != me:
                return "REJECT", [], "Only the account the money left can claim it was unauthorized."
            if pay["decision"] != "APPROVED":
                return "REJECT", [], "The payment did not execute; no money moved."
            if self.view.related_before(me, pay["receiver"], at):
                return "REJECT", [], "The complainant had dealt with this payee before."
            return "APPROVE", [{"type": "REFUND_PAYMENT", "amount_cents": pay["amount_cents"]}], \
                "Payee unknown to the complainant; treated as unauthorized."

        if kind == "FALSELY_FLAGGED_PAYMENT":
            if pay["decision"] == "APPROVED":
                return "REJECT", [], "The payment was approved."
            agreed = job is not None and {job["buyer"], job["provider"]} == {pay["sender"], pay["receiver"]}
            if agreed or self.view.related_before(pay["sender"], pay["receiver"], at):
                acts = [{"type": "CANCEL_HELD_PAYMENT"}] if pay["decision"] == "HELD" else []
                return "APPROVE", acts + [{"type": "ALLOW_RESUBMISSION"}], \
                    "The payment matches an agreed job between known parties. Cleared: send it again."
            return "REJECT", [], "No job or prior dealings support this payment."

        if kind == "PROCESSING_ERROR":
            if pay["decision"] != "APPROVED":
                return "REJECT", [], "The payment did not execute; no money moved."
            dupes = self.view.duplicates_of(pay["transaction_id"])
            if dupes:
                return "APPROVE", [{"type": "REFUND_PAYMENT", "amount_cents": pay["amount_cents"]}], \
                    f"Duplicate of {dupes[0]}."
            if job and job["provider"] != pay["receiver"] and pay["sender"] == job["buyer"]:
                return "APPROVE", [{"type": "REFUND_PAYMENT", "amount_cents": pay["amount_cents"]}], \
                    "Payment for the job reached the wrong account."
            if job and job["paid_cents"] > job["price_cents"]:
                over = min(job["paid_cents"] - job["price_cents"], pay["amount_cents"])
                return "APPROVE", [{"type": "REFUND_PAYMENT", "amount_cents": over}], "Paid more than the agreed price."
            if pay["receiver"] == me:
                return "APPROVE", [], "The payment is confirmed as credited to your account."
            if not self.view.related_before(pay["sender"], pay["receiver"], at):
                return "APPROVE", [{"type": "REFUND_PAYMENT", "amount_cents": pay["amount_cents"]}], \
                    "Payee has no relationship with the sender (misdirected)."
            return "REJECT", [], "No processing error found."

        return "REJECT", [], f"Unknown dispute type {kind}."


def due_after(rng: random.Random) -> timedelta:
    """When a decision lands, in simulated time, after filing."""
    return timedelta(hours=rng.uniform(2.0, 6.0))
