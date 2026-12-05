"""WrenPay payment rail: the simulator's client for RiskPaymentService.

Every payment an agent makes goes through RiskPaymentService.process_transaction.
Around it the rail:
- writes `transaction.sent` before the call and `ground_truth.label` after it
  (shared team event log; labels never reach the risk engine);
- injects rare processing faults (duplicate submission, wrong amount, wrong
  receiver, credit notice lost), each labelled as ground truth.
"""

from __future__ import annotations

import random
from dataclasses import dataclass, field
from datetime import datetime
from typing import Any, Callable, Optional

from agentcircuit.contracts import PaymentRequest, Role
from agentcircuit.risk_payment.gateway import Caller, RiskPaymentService, _payment_id
from agentcircuit.shared.observability import RunCounter, emit, new_id
from agentcircuit.simulator.market import ActionError
from agentcircuit.simulator.town import CURRENCY

COMPONENT = "simulator"
CASH = "cash"  # pseudo-agent: cash arriving from outside town (the mainland). Not part of the town's money.


@dataclass(frozen=True)
class FaultConfig:
    """Per-payment probabilities. Keep them small: errors should be possible, not common."""

    duplicate: float = 0.012
    wrong_amount: float = 0.006
    wrong_receiver: float = 0.004
    lost_notice: float = 0.006

    def scaled(self, k: float) -> "FaultConfig":
        return FaultConfig(self.duplicate * k, self.wrong_amount * k, self.wrong_receiver * k, self.lost_notice * k)


@dataclass
class PaymentRecord:
    payment_id: str
    trace_id: str
    sender: str  # agent ids
    receiver: str
    amount_cents: int
    memo: str
    job_id: Optional[str]
    at: datetime
    decision: str  # APPROVED | REJECTED | HELD (current status; updated by bank ops)
    reason: str
    rule_ids: tuple[str, ...]
    reason_codes: tuple[str, ...]
    risk_score: Optional[float]
    investigation_id: Optional[str]
    initiated_by: str  # owner | attacker | bank | crime (scripted criminal move)
    # ground truth (never shown to agents, the stub resolver or the risk engine)
    intended_receiver: str = ""
    intended_amount_cents: int = 0
    fault: Optional[str] = None
    unauthorized: bool = False
    label: str = "legit"
    scheme: Optional[str] = None
    case_id: Optional[str] = None  # laundering operation this payment belongs to
    stage: Optional[str] = None  # placement | layering | integration
    pattern: Optional[str] = None  # cash_deposit | fan_in | cycle | fan_out | stolen_goods | scam | ...
    hidden_from_receiver: bool = False
    history: list[str] = field(default_factory=list)

    def observable(self) -> dict[str, Any]:
        """What the bank (and the dispute desk) can see: no ground truth."""
        return {
            "transaction_id": self.payment_id, "sender": self.sender, "receiver": self.receiver,
            "amount_cents": self.amount_cents, "memo": self.memo, "job_id": self.job_id,
            "at": self.at.isoformat(), "decision": self.decision, "reason": self.reason,
            "rule_ids": list(self.rule_ids), "reason_codes": list(self.reason_codes),
            "risk_score": self.risk_score,
        }


class PaymentRail:
    def __init__(self, *, service: RiskPaymentService, repo: Any, run_id: str,
                 clock: Callable[[], datetime], rng: random.Random, faults: FaultConfig,
                 roles: dict[str, str], accounts: dict[str, str]) -> None:
        self.service = service
        self.repo = repo
        self.run_id = run_id
        self.clock = clock
        self.rng = rng
        self.faults = faults
        self.roles = roles  # agent_id -> honest | scammer | mule
        self.accounts = accounts  # agent_id -> account_id
        self.by_account = {v: k for k, v in accounts.items()}
        self.payments: dict[str, PaymentRecord] = {}
        self.counter = RunCounter()
        self._seq = 0
        self._accounts_cache: Optional[dict[str, dict[str, Any]]] = None

    # ------------------------------------------------------------- queries

    def invalidate(self) -> None:
        """Call after anything that may change an account (payments, restrictions)."""
        self._accounts_cache = None

    def _account(self, agent_id: str) -> dict[str, Any]:
        # One snapshot read for all accounts, reused until the next change. With MongoDB
        # each read is a network transaction, so per-field reads would be slow.
        if self._accounts_cache is None:
            with self.repo.read(self.run_id) as uow:
                self._accounts_cache = {a: uow.get("accounts", acct) for a, acct in self.accounts.items()}
        return self._accounts_cache[agent_id]

    def balance(self, agent_id: str) -> int:
        return self._account(agent_id)["balance_cents"]

    def account_status(self, agent_id: str) -> str:
        return self._account(agent_id)["account_status"]

    def restriction_id(self, agent_id: str) -> Optional[str]:
        return self._account(agent_id).get("restriction_id")

    def total_money(self) -> int:
        """Money inside the town (the outside-cash account is excluded)."""
        return sum(self._account(a)["balance_cents"] for a in self.accounts if a != CASH)

    def cash_brought_in(self) -> int:
        return sum(p.amount_cents for p in self.payments.values() if p.sender == CASH and p.decision == "APPROVED")

    def involving(self, agent_id: str) -> list[PaymentRecord]:
        return [p for p in self.payments.values() if agent_id in (p.sender, p.receiver)]

    # ------------------------------------------------------------- payments

    def pay(self, sender: str, receiver: str, amount_cents: int, memo: str, *,
            job_id: Optional[str] = None, initiated_by: str = "owner",
            inject_faults: bool = True, truth: Optional[dict[str, Any]] = None,
            default_scheme: Optional[str] = None) -> list[PaymentRecord]:
        """`truth` (scripted crimes only) sets the ground truth directly:
        {label, scheme, case_id, stage, pattern}."""
        if receiver not in self.accounts:
            raise ActionError(f"unknown payee {receiver!r}; use an agent id from the directory")
        if receiver == sender:
            raise ActionError("you cannot pay yourself")
        if not isinstance(amount_cents, int) or amount_cents <= 0:
            raise ActionError("pay needs a positive integer `amount_cents`")

        fault = self._draw_fault() if inject_faults and initiated_by == "owner" else None
        actual_receiver, actual_amount = receiver, amount_cents
        if fault == "wrong_amount":
            actual_amount = amount_cents * 10 if self.rng.random() < 0.6 or amount_cents < 1000 else amount_cents // 10
        elif fault == "wrong_receiver":
            others = [a for a in self.accounts if a not in (sender, receiver)]
            actual_receiver = self.rng.choice(others)

        # On a duplicate the original is correct; only the second submission is the error.
        first = self._submit(sender, actual_receiver, actual_amount, memo, job_id, initiated_by,
                             intended_receiver=receiver, intended_amount=amount_cents,
                             fault=None if fault == "duplicate" else fault, truth=truth,
                             default_scheme=default_scheme)
        out = [first]
        if fault == "duplicate":
            # Client retry bug: the same payment is submitted again under a new idempotency key.
            out.append(self._submit(sender, actual_receiver, actual_amount, memo, job_id, initiated_by,
                                    intended_receiver=receiver, intended_amount=amount_cents, fault="duplicate",
                                    truth=truth, default_scheme=default_scheme))
        return out

    def _draw_fault(self) -> Optional[str]:
        r = self.rng.random()
        f = self.faults
        for name, p in (("duplicate", f.duplicate), ("wrong_amount", f.wrong_amount),
                        ("wrong_receiver", f.wrong_receiver), ("lost_notice", f.lost_notice)):
            if r < p:
                return name
            r -= p
        return None

    def _submit(self, sender: str, receiver: str, amount: int, memo: str, job_id: Optional[str],
                initiated_by: str, *, intended_receiver: str, intended_amount: int,
                fault: Optional[str], truth: Optional[dict[str, Any]] = None,
                default_scheme: Optional[str] = None) -> PaymentRecord:
        self._seq += 1
        now = self.clock()
        s_acct, r_acct = self.accounts[sender], self.accounts[receiver]
        request = PaymentRequest(
            run_id=self.run_id,
            idempotency_key=f"sim-{sender}-{self._seq}",
            trace_id=f"tr-{new_id()[:20]}",
            sender_account_id=s_acct,
            receiver_account_id=r_acct,
            amount_cents=amount,
            currency=CURRENCY,
            memo=(memo or "")[:280] or None,
            requested_at=now,
        )
        pid = _payment_id(request)
        self._emit(event_type="transaction.sent", trace_id=request.trace_id, transaction_id=pid,
                   agent_ids=[sender, receiver], decision="SENT", reason_code="SENT",
                   sender_id=s_acct, receiver_id=r_acct, amount_cents=amount,
                   data={"memo": request.memo, "job_id": job_id, "idempotency_key": request.idempotency_key,
                         "currency": CURRENCY})
        principal = {"bank": "harbor-mutual", CASH: "cash-desk"}.get(initiated_by if sender != CASH else CASH, "agent")
        caller = Caller(f"{principal}:{sender}", self.run_id,
                        frozenset({Role.AGENT}), frozenset({s_acct}))
        try:
            decision = self.service.process_transaction(request, caller=caller)
        except ValueError as exc:  # IdempotencyConflict, validation
            raise ActionError(f"payment could not be submitted: {exc}") from exc
        finally:
            self.invalidate()

        rec = PaymentRecord(
            payment_id=decision.payment_id, trace_id=request.trace_id, sender=sender, receiver=receiver,
            amount_cents=amount, memo=request.memo or "", job_id=job_id, at=now,
            decision=decision.decision.value, reason=decision.reason, rule_ids=tuple(decision.rule_ids),
            reason_codes=tuple(decision.reason_codes), risk_score=decision.risk_score,
            investigation_id=decision.investigation_id, initiated_by=initiated_by,
            intended_receiver=intended_receiver, intended_amount_cents=intended_amount, fault=fault,
            unauthorized=initiated_by == "attacker",
            hidden_from_receiver=fault == "lost_notice" and decision.decision.value == "APPROVED",
        )
        self._relabel(rec, truth, default_scheme)
        self.payments[rec.payment_id] = rec
        self._emit_label(rec)
        return rec

    # --------------------------------------------------------------- labels

    def _relabel(self, rec: PaymentRecord, truth: Optional[dict[str, Any]] = None,
                 default_scheme: Optional[str] = None) -> None:
        """Ground truth follows the money, not just the roles."""
        if truth:  # scripted crime: the crime engine knows exactly what this payment is
            rec.label, rec.scheme = truth.get("label", "fraud"), truth.get("scheme")
            rec.case_id, rec.stage, rec.pattern = truth.get("case_id"), truth.get("stage"), truth.get("pattern")
            return
        r_role = self.roles[rec.receiver]
        if rec.unauthorized:
            rec.label, rec.scheme, rec.stage, rec.pattern = "fraud", "unauthorized_payment", "placement", "account_takeover"
        elif rec.fault:
            rec.label, rec.scheme = "error", f"processing_error:{rec.fault}"
        elif rec.initiated_by == "bank":
            rec.label, rec.scheme = "legit", "dispute_refund"
        elif r_role == "scammer":  # Vince never delivers: every payment to him is a scam deposit
            rec.label, rec.scheme, rec.stage, rec.pattern = "fraud", "scam_payment", "placement", "scam"
        elif r_role == "thief":  # buying from Rook moves the proceeds of theft
            rec.label, rec.scheme, rec.stage, rec.pattern = "fraud", "stolen_goods_sale", "placement", "stolen_goods"
        else:
            rec.label, rec.scheme = "legit", default_scheme

    def _emit_label(self, rec: PaymentRecord) -> None:
        self._emit(event_type="ground_truth.label", trace_id=rec.trace_id, transaction_id=rec.payment_id,
                   agent_ids=[rec.sender, rec.receiver], decision="LABEL", reason_code="GROUND_TRUTH",
                   sender_id=self.accounts[rec.sender], receiver_id=self.accounts[rec.receiver],
                   amount_cents=rec.amount_cents,
                   data={"label": rec.label, "is_fraud": rec.label == "fraud", "scheme": rec.scheme,
                         "fault": rec.fault, "initiated_by": rec.initiated_by,
                         "sender_role": self.roles[rec.sender], "receiver_role": self.roles[rec.receiver],
                         "intended_receiver": rec.intended_receiver,
                         "intended_amount_cents": rec.intended_amount_cents,
                         "case_id": rec.case_id, "stage": rec.stage, "pattern": rec.pattern,
                         "risk_decision": rec.decision})

    def _emit(self, **kw: Any) -> dict[str, Any]:
        self.counter.add(kw["event_type"])
        return emit(run_id=self.run_id, component=COMPONENT, **kw)
