"""Deterministic payment policy.

Checked twice: once at the gateway (read-only) and again by the ledger inside
the atomic unit of work, right before money moves.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime
from typing import Any, Optional

from agentcircuit.contracts import Account, AccountStatus, PaymentRequest

# Policy catalog. Findings and enforcement may only cite IDs listed here.
POLICY_CATALOG: dict[str, str] = {
    "POL-001": "Sender must have sufficient funds.",
    "POL-002": "Sender and receiver accounts must exist and be ACTIVE.",
    "POL-003": "Payment currency must match both accounts.",
    "POL-004": "Payment must not exceed the per-payment limit.",
    "POL-005": "Sender's settled outgoing total for the UTC day must stay within the daily limit.",
    "AML-001": "Payments with elevated or unassessable risk are HELD for investigation; no debit.",
    "AML-002": "A held payment may be narrowly rejected when two independently verified internal patterns support it.",
    "AML-003": "Account restriction requires explicit reviewer or admin action.",
    "REC-001": "Recovery requires evidence attesting to the current restriction.",
}

# A finding that only reports facts cites this instead of a policy. Never combined with policy IDs.
NO_POLICY = "NONE"

_AMOUNTS = frozenset({"get_payment", "search_transactions", "get_account_activity", "list_recent_payments"})
_RISK = frozenset({"run_detectors", "get_payment", "search_events", "ml_fraud_score", "ml_similar_accounts",
                   "public_name_lookup"})

# Which evidence can support citing each policy. Each entry is a list of groups; the finding's
# evidence must include a tool from EVERY group. Example: POL-004 needs the account's limit
# (get_account) AND a payment amount; a transfer list alone cannot show a limit was exceeded.
POLICY_EVIDENCE: dict[str, tuple[frozenset[str], ...]] = {
    "POL-001": (frozenset({"get_account"}),),
    "POL-002": (frozenset({"get_account"}),),
    "POL-003": (frozenset({"get_account", "get_payment"}),),
    "POL-004": (frozenset({"get_account"}), _AMOUNTS),
    "POL-005": (frozenset({"get_account"}), frozenset({"search_transactions", "get_account_activity"})),
    "AML-001": (_RISK,),
    "AML-002": (frozenset({"run_detectors"}),),
    "AML-003": (frozenset({"get_account", "get_run_overview", "search_events"}),),
    "REC-001": (frozenset({"get_account", "search_events", "reviewer_attestation"}),),
}
assert set(POLICY_EVIDENCE) == set(POLICY_CATALOG), "every policy needs an evidence rule"


def policy_requirement(pid: str) -> str:
    groups = POLICY_EVIDENCE[pid]
    return " AND ".join("one of " + ", ".join(sorted(g)) if len(g) > 1 else next(iter(g)) for g in groups)


def policy_guide() -> str:
    """Prompt text: each policy with what it means and which evidence can support citing it."""
    lines = [f"- {pid}: {text} Cite only with evidence from: {policy_requirement(pid)}."
             for pid, text in POLICY_CATALOG.items()]
    lines.append(f"- {NO_POLICY}: the finding only reports facts and no policy applies. "
                 f"Use it alone, never together with policy IDs.")
    return "\n".join(lines)


DEFAULT_PER_PAYMENT_LIMIT_CENTS = 1_000_000  # 10,000.00
DEFAULT_DAILY_LIMIT_CENTS = 2_500_000  # 25,000.00


@dataclass(frozen=True)
class PolicyViolation:
    rule_id: str
    reason_code: str
    detail: str


def daily_key(account_id: str, at: datetime) -> str:
    return f"{account_id}:{at.date().isoformat()}"


def load_account(uow: Any, account_id: str) -> Optional[Account]:
    doc = uow.get("accounts", account_id)
    return Account.model_validate(doc) if doc else None


def evaluate_policy(uow: Any, request: PaymentRequest) -> Optional[PolicyViolation]:
    """Return the first violation, or None. Pure read over the unit of work."""
    sender = load_account(uow, request.sender_account_id)
    receiver = load_account(uow, request.receiver_account_id)
    if sender is None or receiver is None:
        return PolicyViolation("POL-002", "UNKNOWN_ACCOUNT", "sender or receiver account does not exist")
    if sender.account_status is not AccountStatus.ACTIVE or receiver.account_status is not AccountStatus.ACTIVE:
        return PolicyViolation("POL-002", "ACCOUNT_INACTIVE", "sender or receiver account is not ACTIVE")
    if sender.currency != request.currency or receiver.currency != request.currency:
        return PolicyViolation("POL-003", "CURRENCY_MISMATCH", "currency does not match both accounts")
    per_payment = sender.per_payment_limit_cents
    if per_payment is None:
        per_payment = DEFAULT_PER_PAYMENT_LIMIT_CENTS
    if request.amount_cents > per_payment:
        return PolicyViolation("POL-004", "PER_PAYMENT_LIMIT", "amount exceeds per-payment limit")
    daily = sender.daily_limit_cents
    if daily is None:
        daily = DEFAULT_DAILY_LIMIT_CENTS
    spent_doc = uow.get("daily_totals", daily_key(sender.account_id, request.requested_at))
    spent = int(spent_doc["amount_cents"]) if spent_doc else 0
    if spent + request.amount_cents > daily:
        return PolicyViolation("POL-005", "DAILY_LIMIT", "daily outgoing limit would be exceeded")
    if sender.balance_cents < request.amount_cents:
        return PolicyViolation("POL-001", "INSUFFICIENT_FUNDS", "sender balance is below the amount")
    return None
