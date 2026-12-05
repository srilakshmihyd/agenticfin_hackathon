"""RiskPaymentService: the only mutation boundary for payments and accounts.

process_transaction pipeline:
  caller checks -> idempotency -> policy -> graph + detectors + scoring
    -> low risk:  ledger.settle inside repository.atomic   => APPROVED/EXECUTED
    -> violation: record rejection                          => REJECTED/NOT_EXECUTED
    -> elevated or incomplete risk: hold + queue, no debit  => HELD/NOT_EXECUTED

Reviewer operations (review_held_payment, restrict_account, recover_account,
flag_relationship) also live here. A held payment can only end REJECTED or
stay HELD. Nothing here, or anywhere else, releases a hold.
"""

from __future__ import annotations

import hashlib
from dataclasses import dataclass, field
from datetime import datetime
from typing import Any, Callable, Optional, get_args

from agentcircuit.contracts import (
    Account,
    AccountStatus,
    Decision,
    Evidence,
    EvidenceSource,
    EvidenceStatus,
    ExecutionStatus,
    PaymentDecision,
    PaymentRequest,
    ReviewAction,
    Role,
    iso,
    utcnow,
)
from agentcircuit.shared.observability import ReasonCode, RunCounter, Span, emit, new_id
from agentcircuit.risk_payment import hold_queue, investigation, ledger
from agentcircuit.risk_payment.assessment import assess
from agentcircuit.risk_payment.detectors import DetectorConfig
from agentcircuit.risk_payment.policy import PolicyViolation, evaluate_policy
from agentcircuit.risk_payment.scoring import ScoringConfig

COMPONENT = "risk_payment"
_KNOWN_REASON_CODES = frozenset(get_args(ReasonCode))


class AuthorizationError(PermissionError):
    pass


class IdempotencyConflict(ValueError):
    """The idempotency key was already used with a different request."""


class ReviewError(ValueError):
    pass


@dataclass(frozen=True)
class Caller:
    """Built by trusted authentication code, never from request data."""

    principal_id: str
    run_id: str
    roles: frozenset[Role] = field(default_factory=lambda: frozenset({Role.AGENT}))
    account_ids: frozenset[str] = field(default_factory=frozenset)

    def has(self, *roles: Role) -> bool:
        return bool(self.roles.intersection(roles))


def _payment_id(request: PaymentRequest) -> str:
    raw = f"{request.run_id}:{request.idempotency_key}".encode()
    return "pay-" + hashlib.sha256(raw).hexdigest()[:20]


class RiskPaymentService:
    def __init__(
        self,
        repository: Any,
        *,
        detector_cfg: DetectorConfig = DetectorConfig(),
        scoring_cfg: ScoringConfig = ScoringConfig(),
        clock: Callable[[], datetime] = utcnow,
    ) -> None:
        self.repository = repository
        self.detector_cfg = detector_cfg
        self.scoring_cfg = scoring_cfg
        self.clock = clock
        self.counter = RunCounter()

    # ------------------------------------------------------------- audit helper

    def _emit(self, **kw: Any) -> dict[str, Any]:
        self.counter.add(kw["event_type"])
        return emit(component=COMPONENT, **kw)

    def _owners(self, uow: Any, account_ids: list[str]) -> list[str]:
        out = []
        for a in account_ids:
            doc = uow.get("accounts", a)
            out.append(doc["agent_id"] if doc else a)
        return out

    # ------------------------------------------------------------ setup (admin)

    def open_account(self, account: Account, *, caller: Caller) -> Account:
        if not caller.has(Role.ADMIN):
            raise AuthorizationError("only admins open accounts")
        if account.run_id != caller.run_id:
            raise AuthorizationError("account belongs to a different run")

        def _open(uow: Any) -> Account:
            if uow.get("accounts", account.account_id) is not None:
                raise ValueError("account already exists")
            uow.put("accounts", account.account_id, account.model_dump(mode="json"))
            return account

        return self.repository.atomic(account.run_id, _open)

    # ------------------------------------------------------- main entry point

    def process_transaction(self, request: PaymentRequest, *, caller: Caller) -> PaymentDecision:
        if not isinstance(request, PaymentRequest):
            raise TypeError("request must be a validated PaymentRequest")
        if request.run_id != caller.run_id:
            raise AuthorizationError("caller is not authorised for this run")
        if request.sender_account_id not in caller.account_ids:
            raise AuthorizationError("caller does not own the sender account")

        payment_id = _payment_id(request)
        trace_id = request.trace_id or payment_id
        now = self.clock()
        span = Span()  # times the whole evaluation; reported on risk.decision

        with self.repository.read(request.run_id) as uow:
            prior = self._replay(uow, request)
            if prior is not None:
                return prior
            owners = self._owners(uow, [request.sender_account_id, request.receiver_account_id])

        received = self._emit(
            event_type="transaction.received",
            run_id=request.run_id,
            trace_id=trace_id,
            transaction_id=payment_id,
            agent_ids=owners,
            decision="RECEIVED",
            reason_code="OK",
            sender_id=request.sender_account_id,
            receiver_id=request.receiver_account_id,
            amount_cents=request.amount_cents,
            data={"idempotency_key": request.idempotency_key, "currency": request.currency},
        )
        parent = received["span_id"]

        def _decide(uow: Any) -> tuple[PaymentDecision, dict[str, Any]]:
            # Re-check inside the unit of work in case a concurrent duplicate won.
            prior = self._replay(uow, request)
            if prior is not None:
                return prior, {"replayed": True}
            violation = evaluate_policy(uow, request)
            if violation is not None:
                decision = ledger.reject(uow, request, payment_id=payment_id, violation=violation, now=now)
                self._store_payment(uow, request, payment_id, decision)
                return decision, {}
            outcome, assessment = assess(
                uow, request, payment_id=payment_id, at=now,
                detector_cfg=self.detector_cfg, scoring_cfg=self.scoring_cfg,
            )
            signals = [s.model_dump(mode="json") for s in assessment.signals]
            meta = {"risk": {"score": assessment.score, "complete": assessment.complete,
                             "signals": signals, "incomplete_reasons": list(assessment.incomplete_reasons)}}
            if not assessment.hold:
                decision = ledger.settle(uow, request, payment_id=payment_id, risk_score=assessment.score, now=now)
            else:
                decision = self._hold(uow, request, payment_id, assessment, signals, now)
            self._store_payment(uow, request, payment_id, decision)
            return decision, meta

        decision, meta = self.repository.atomic(request.run_id, _decide)
        if meta.get("replayed"):
            return decision
        self._emit_decision(request, decision, meta, owners, trace_id, parent, span.timing())
        return decision

    # --------------------------------------------------------------- internals

    def _replay(self, uow: Any, request: PaymentRequest) -> Optional[PaymentDecision]:
        record = uow.get("idempotency_keys", request.idempotency_key)
        if record is None:
            return None
        if record["fingerprint"] != request.fingerprint():
            raise IdempotencyConflict("idempotency key reused with a different request")
        return PaymentDecision.model_validate(uow.get("decisions", record["payment_id"]))

    def _store_payment(self, uow: Any, request: PaymentRequest, payment_id: str, decision: PaymentDecision) -> None:
        uow.put("payment_requests", payment_id, {
            "run_id": request.run_id,
            "payment_id": payment_id,
            "transaction_id": payment_id,  # covered by the unique (run, data.transaction_id) index
            "idempotency_key": request.idempotency_key,  # covered by the unique idempotency index
            "request": request.model_dump(mode="json"),
            "status": decision.decision.value,
            "history": [{"from": None, "to": decision.decision.value, "at": iso(decision.decided_at)}],
        })

    def _hold(self, uow, request, payment_id, assessment, signals, now) -> PaymentDecision:
        investigation_id = "inv-" + payment_id.removeprefix("pay-")
        reason_codes = tuple(s.reason_code for s in assessment.signals) or ()
        if not assessment.complete:
            reason_codes = reason_codes + ("ANALYSIS_INCOMPLETE",)
        decision = PaymentDecision(
            run_id=request.run_id,
            payment_id=payment_id,
            idempotency_key=request.idempotency_key,
            decision=Decision.HELD,
            execution=ExecutionStatus.NOT_EXECUTED,
            rule_ids=("AML-001",),
            reason_codes=reason_codes or ("RISK_HOLD",),
            reason="elevated risk" if assessment.complete else "risk analysis incomplete",
            risk_score=assessment.score,
            investigation_id=investigation_id,
            decided_at=now,
        )
        ledger.record_decision(uow, request, decision)
        investigation.create(uow, run_id=request.run_id, investigation_id=investigation_id,
                             payment_id=payment_id, now=now, signals=signals)
        hold_queue.enqueue(uow, run_id=request.run_id, payment_id=payment_id,
                           investigation_id=investigation_id, now=now, idempotency_key=request.idempotency_key)
        return decision

    def _emit_decision(self, request, decision: PaymentDecision, meta, owners, trace_id, parent, timing) -> None:
        risk = meta.get("risk", {})
        cycle_agents: list[str] = []
        for s in risk.get("signals", []):
            if s["detector"] == "cycle":
                cycle_agents = list(s["agent_ids"])
        reason_code = decision.reason_codes[0] if decision.reason_codes else "OK"
        if reason_code not in _KNOWN_REASON_CODES:
            reason_code = "RISK_HOLD"
        self._emit(
            event_type="risk.decision",
            run_id=request.run_id,
            trace_id=trace_id,
            parent_span_id=parent,
            start_ns=timing["start_ns"],
            end_ns=timing["end_ns"],
            transaction_id=decision.payment_id,
            investigation_id=decision.investigation_id,
            agent_ids=owners,
            decision=decision.decision.value,
            reason_code=reason_code,
            reason=decision.reason,
            rule_id=decision.rule_ids[0] if decision.rule_ids else None,
            sender_id=request.sender_account_id,
            receiver_id=request.receiver_account_id,
            amount_cents=request.amount_cents,
            data={
                "execution": decision.execution.value,
                "rule_ids": list(decision.rule_ids),
                "reason_codes": list(decision.reason_codes),
                "risk_score": decision.risk_score,
                "risk_complete": risk.get("complete"),
                "signals": risk.get("signals", []),
                "cycle_account_ids": cycle_agents,
                "transfer_id": decision.transfer_id,
            },
        )
        if decision.decision is Decision.APPROVED:
            self._emit(
                event_type="ledger.transfer",
                run_id=request.run_id,
                trace_id=trace_id,
                transaction_id=decision.payment_id,
                agent_ids=owners,
                decision="COMPLETED",
                reason_code="OK",
                sender_id=request.sender_account_id,
                receiver_id=request.receiver_account_id,
                amount_cents=request.amount_cents,
                data={"transfer_id": decision.transfer_id},
            )
        elif decision.decision is Decision.HELD:
            self._emit(
                event_type="hold.enqueued",
                run_id=request.run_id,
                trace_id=trace_id,
                transaction_id=decision.payment_id,
                investigation_id=decision.investigation_id,
                agent_ids=owners,
                decision="ENQUEUED",
                reason_code="RISK_HOLD",
            )

    # ------------------------------------------------------- reviewer actions

    def _require_reviewer(self, caller: Caller, run_id: str) -> None:
        if caller.run_id != run_id:
            raise AuthorizationError("caller is not authorised for this run")
        if not caller.has(Role.REVIEWER, Role.ADMIN):
            raise AuthorizationError("reviewer or admin role required")

    def review_held_payment(
        self, *, run_id: str, payment_id: str, action: ReviewAction | str, reason: str, caller: Caller
    ) -> PaymentDecision:
        """MAINTAIN_HOLD or REJECT only. There is no release action."""
        self._require_reviewer(caller, run_id)
        try:
            action = ReviewAction(action)
        except ValueError as exc:
            raise ReviewError("review action must be MAINTAIN_HOLD or REJECT") from exc
        now = self.clock()

        def _review(uow: Any) -> PaymentDecision:
            payment = uow.get("payment_requests", payment_id)
            if payment is None:
                raise ReviewError("payment not found")
            if payment["status"] != Decision.HELD.value:
                raise ReviewError(f"payment is {payment['status']}, not HELD")
            if action is ReviewAction.REJECT:
                return investigation.reject_held(
                    uow, payment, now=now, rule_id="AML-001", reason_code="REVIEWER_ACTION",
                    reason=reason[:280], actor=f"reviewer:{caller.principal_id}",
                )
            history = list(payment.get("history", []))
            history.append({"from": "HELD", "to": "HELD", "action": "MAINTAIN_HOLD",
                            "actor": f"reviewer:{caller.principal_id}", "at": iso(now)})
            payment["history"] = history
            uow.put("payment_requests", payment_id, payment)
            return PaymentDecision.model_validate(uow.get("decisions", payment_id))

        decision = self.repository.atomic(run_id, _review)
        terminal = action is ReviewAction.REJECT
        self._emit(
            event_type="risk.resolution" if terminal else "review.decision",
            run_id=run_id,
            transaction_id=payment_id,
            investigation_id=decision.investigation_id,
            agent_ids=[caller.principal_id],
            decision="REJECTED" if terminal else "MAINTAIN_HOLD",
            reason_code="REVIEWER_ACTION",
            reason=reason[:280],
            rule_id="AML-001",
        )
        return decision

    def restrict_account(
        self, *, run_id: str, account_id: str, reason: str, evidence_ids: list[str], caller: Caller,
        payment_id: Optional[str] = None,
    ) -> str:
        """AML-003: restriction only by explicit reviewer/admin action.

        payment_id names the payment whose review led to the restriction, when
        there is one. It is recorded and logged so a restriction can be joined
        to its cause; it changes nothing about who may restrict or why."""
        self._require_reviewer(caller, run_id)
        now = self.clock()
        restriction_id = "rst-" + new_id()[:16]

        def _restrict(uow: Any) -> str:
            doc = uow.get("accounts", account_id)
            if doc is None:
                raise ReviewError("account not found")
            for ev_id in evidence_ids:
                if uow.get("evidence", ev_id) is None:
                    raise ReviewError(f"evidence {ev_id} was not issued in this run")
            account = Account.model_validate(doc)
            if account.account_status is AccountStatus.CLOSED:
                raise ReviewError("account is closed")
            uow.put("accounts", account_id, account.model_copy(
                update={"account_status": AccountStatus.RESTRICTED, "restriction_id": restriction_id}
            ).model_dump(mode="json"))
            uow.put("restrictions", restriction_id, {
                "run_id": run_id, "restriction_id": restriction_id, "account_id": account_id,
                "reason": reason[:280], "evidence_ids": evidence_ids, "rule_id": "AML-003",
                "actor": caller.principal_id, "created_at": iso(now), "active": True,
                "payment_id": payment_id,
            })
            return restriction_id

        rid = self.repository.atomic(run_id, _restrict)
        self._emit(event_type="account.restricted", run_id=run_id, agent_ids=[account_id],
                   transaction_id=payment_id, decision="RESTRICTED", reason_code="REVIEWER_ACTION", rule_id="AML-003",
                   reason=reason[:280], data={"restriction_id": rid, "evidence_ids": evidence_ids})
        return rid

    def attest_restriction(
        self, *, run_id: str, restriction_id: str, summary: str, caller: Caller
    ) -> str:
        """Reviewer-issued evidence that a restriction's cause is resolved."""
        self._require_reviewer(caller, run_id)
        now = self.clock()
        ev = Evidence(
            run_id=run_id, evidence_id="ev-att-" + new_id()[:16], source=EvidenceSource.REVIEWER,
            status=EvidenceStatus.VERIFIED, tool="reviewer_attestation", summary=summary[:280],
            data={"reviewer": caller.principal_id}, attests_restriction_id=restriction_id, issued_at=now,
        )

        def _attest(uow: Any) -> str:
            if uow.get("restrictions", restriction_id) is None:
                raise ReviewError("restriction not found")
            uow.put("evidence", ev.evidence_id, ev.model_dump(mode="json"))
            return ev.evidence_id

        return self.repository.atomic(run_id, _attest)

    def recover_account(
        self, *, run_id: str, account_id: str, evidence_ids: list[str], caller: Caller
    ) -> None:
        """REC-001: recovery needs VERIFIED evidence attesting to the account's
        *current* restriction. Recovery never releases held payments."""
        self._require_reviewer(caller, run_id)
        now = self.clock()

        def _recover(uow: Any) -> str:
            doc = uow.get("accounts", account_id)
            if doc is None:
                raise ReviewError("account not found")
            account = Account.model_validate(doc)
            if account.account_status is not AccountStatus.RESTRICTED or not account.restriction_id:
                raise ReviewError("account is not restricted")
            ok = False
            for ev_id in evidence_ids:
                doc = uow.get("evidence", ev_id)
                if doc is None:
                    continue
                ev = Evidence.model_validate(doc)
                if ev.status is EvidenceStatus.VERIFIED and ev.attests_restriction_id == account.restriction_id:
                    ok = True
            if not ok:
                raise ReviewError("no verified evidence attests to the current restriction (REC-001)")
            restriction = uow.get("restrictions", account.restriction_id)
            restriction.update(active=False, lifted_at=iso(now), lifted_by=caller.principal_id)
            uow.put("restrictions", account.restriction_id, restriction)
            uow.put("accounts", account_id, account.model_copy(
                update={"account_status": AccountStatus.ACTIVE, "restriction_id": None}
            ).model_dump(mode="json"))
            return restriction["restriction_id"]

        rid = self.repository.atomic(run_id, _recover)
        self._emit(event_type="account.recovered", run_id=run_id, agent_ids=[account_id],
                   decision="RECOVERED", reason_code="RESTRICTION_ATTESTED", rule_id="REC-001",
                   data={"restriction_id": rid, "evidence_ids": evidence_ids})

    def flag_relationship(self, *, run_id: str, sender: str, receiver: str, reason: str, caller: Caller) -> None:
        self._require_reviewer(caller, run_id)
        now = self.clock()
        self.repository.atomic(run_id, lambda uow: investigation.flag_relationship(
            uow, run_id=run_id, sender=sender, receiver=receiver, reason=reason[:280],
            actor=f"reviewer:{caller.principal_id}", now=now))

    # ------------------------------------------------------------ dispute handoff

    def dispute_handoff(
        self, *, run_id: str, payment_id: str, complainant_id: str, complaint: str,
        uploaded_evidence: list[dict[str, Any]], caller: Caller, parent_span_id: Optional[str] = None,
    ) -> dict[str, Any]:
        """Read-only payload for the Dispute Agent (format agreed with the
        dispute team). It carries the trace_id so the payment can be followed
        end to end."""
        if caller.run_id != run_id:
            raise AuthorizationError("caller is not authorised for this run")
        with self.repository.read(run_id) as uow:
            payment = uow.get("payment_requests", payment_id)
            if payment is None:
                raise ReviewError("payment not found")
            request = PaymentRequest.model_validate(payment["request"])
            if not (caller.has(Role.REVIEWER, Role.ADMIN) or request.sender_account_id in caller.account_ids
                    or request.receiver_account_id in caller.account_ids):
                raise AuthorizationError("caller is not a party to this payment")
            decision = uow.get("decisions", payment_id)
            inv = uow.get("investigations", decision["investigation_id"]) if decision.get("investigation_id") else None
        return {
            "trace_id": request.trace_id or payment_id,
            "parent_span_id": parent_span_id,
            "transaction_id": payment_id,
            "complainant_id": complainant_id,
            "complaint": complaint,
            "risk_report": {
                "decision": decision["decision"],
                "rule_ids": decision["rule_ids"],
                "reason_codes": decision["reason_codes"],
                "risk_score": decision["risk_score"],
                "investigation": inv and {"status": inv["status"], "enforcement": inv["enforcement"]},
            },
            "transaction": {
                "transaction_id": payment_id,
                "sender_id": request.sender_account_id,
                "receiver_id": request.receiver_account_id,
                "amount": request.amount_cents,
                "amount_cents": request.amount_cents,
                "currency": request.currency,
                "requested_at": iso(request.requested_at),
            },
            "uploaded_evidence": uploaded_evidence,
        }

