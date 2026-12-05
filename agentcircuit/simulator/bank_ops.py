"""Harbor Mutual back office, as seen by the simulator.

- Runs the risk team's hold-queue worker (process_one) in-process on HELD
  payments, with their offline MockModelProvider investigator.
- A stub compliance reviewer that sometimes restricts (freezes) an account
  after an investigation. It acts on heuristic evidence, so honest accounts
  can be frozen by mistake; that is what makes "account falsely frozen"
  disputes possible.
- A stub reviewer that closes stale holds (REJECT), so senders can retry.

Replace these stubs when the real reviewer tooling exists.
"""

from __future__ import annotations

import random
from dataclasses import dataclass
from datetime import datetime, timedelta
from typing import Any, Callable

from agentcircuit.contracts import EvidenceStatus, Role
from agentcircuit.shared.model_provider import MockModelProvider
from agentcircuit.risk_payment import investigation
from agentcircuit.risk_payment.gateway import Caller, ReviewError, RiskPaymentService
from agentcircuit.risk_payment.tools.registry import ToolRegistry
from agentcircuit.risk_payment.worker import process_one
from agentcircuit.risk_payment.workflow import Investigator, create_checkpointer
from agentcircuit.simulator.rail import PaymentRail
from agentcircuit.simulator.town import dollars

Notify = Callable[[str, str, bool], None]  # (agent_id, text, urgent)
Schedule = Callable[[datetime, str, Callable[[], None]], None]  # (at, label, fn)


@dataclass(frozen=True)
class BankOpsConfig:
    investigate_after_min: tuple[int, int] = (20, 90)
    freeze_after_enforced_reject: float = 0.35  # AML-002 rejected the payment
    freeze_after_maintained_hold: float = 0.03  # investigation inconclusive, reviewer freezes anyway
    cleared_grace_h: float = 48.0  # no re-freeze soon after a dispute unfroze the account
    stale_hold_review_h: tuple[float, float] = (4.0, 10.0)


class BankOps:
    def __init__(self, *, service: RiskPaymentService, repo: Any, run_id: str, clock: Callable[[], datetime],
                 rng: random.Random, rail: PaymentRail, notify: Notify, schedule: Schedule,
                 cfg: BankOpsConfig = BankOpsConfig()) -> None:
        self.service, self.repo, self.run_id, self.clock = service, repo, run_id, clock
        self.rng, self.rail, self.notify, self.schedule, self.cfg = rng, rail, notify, schedule, cfg
        self.investigator = Investigator(repository=repo, model=MockModelProvider(), registry=ToolRegistry.load(),
                                         checkpointer=create_checkpointer("memory"), clock=clock)
        self.reviewer = Caller("harbor-mutual:compliance", run_id, frozenset({Role.REVIEWER}))
        self.freezes: list[dict[str, Any]] = []
        self.unfreezes: list[dict[str, Any]] = []
        self.investigations: list[dict[str, Any]] = []
        self.investigated: dict[str, dict[str, Any]] = {}  # payment_id -> investigation outcome
        self.cleared: dict[str, datetime] = {}  # agent -> when a dispute unfroze them

    # ------------------------------------------------------------- holds

    def on_held(self, payment_id: str) -> None:
        lo, hi = self.cfg.investigate_after_min
        self.schedule(self.clock() + timedelta(minutes=self.rng.randint(lo, hi)), "investigate", self._investigate)

    def _investigate(self) -> None:
        while True:
            res = process_one(repository=self.repo, investigator=self.investigator, run_id=self.run_id,
                              worker_id="harbor-mutual-worker", clock=self.clock)
            if res is None:
                return
            self._after_investigation(res)

    def _after_investigation(self, res: Any) -> None:
        rec = self.rail.payments.get(res.payment_id)
        if rec is None:
            return
        with self.repo.read(self.run_id) as uow:
            decision = uow.get("decisions", res.payment_id)
            evidence = investigation.issued_evidence(uow, res.investigation_id)
        rec.decision = decision["decision"]
        rec.history.append(f"{self.clock():%a %H:%M} investigation: {res.action}")
        verified = [eid for eid, ev in evidence.items() if ev.status is EvidenceStatus.VERIFIED]
        self.investigations.append({"payment_id": res.payment_id, "action": res.action, "status": res.status,
                                    "label": rec.label})
        self.investigated[res.payment_id] = {
            "action": res.action, "status": res.status, "verified_evidence": len(verified),
            "patterns": [c.lower() for c in rec.reason_codes] if res.action == "REJECT" else []}
        subject = rec.receiver if "FAN_IN" in rec.reason_codes else rec.sender
        if res.action == "REJECT":
            self.notify(rec.sender, f"Your held payment {rec.payment_id} to {rec.receiver} ({dollars(rec.amount_cents)}) "
                                    "was REJECTED after a risk investigation (AML-002). No money moved.", True)
            if self.rng.random() < self.cfg.freeze_after_enforced_reject:
                self.freeze(subject, f"verified risk patterns on {rec.payment_id}", verified, rec.payment_id,
                            evidence_status="VALID")
        else:
            self.notify(rec.sender, f"Your payment {rec.payment_id} to {rec.receiver} ({dollars(rec.amount_cents)}) "
                                    "remains HELD after review. No money moved.", False)
            if self.rng.random() < self.cfg.freeze_after_maintained_hold:
                self.freeze(subject, f"unresolved risk signals on {rec.payment_id}", verified, rec.payment_id,
                            evidence_status="INVALID")
            lo, hi = self.cfg.stale_hold_review_h
            at = self.clock() + timedelta(hours=self.rng.uniform(lo, hi))
            self.schedule(at, "stale-hold review", lambda pid=rec.payment_id: self._close_stale(pid))

    def _close_stale(self, payment_id: str) -> None:
        rec = self.rail.payments[payment_id]
        try:
            self.service.review_held_payment(run_id=self.run_id, payment_id=payment_id, action="REJECT",
                                             reason="stale hold closed by compliance; sender may resubmit",
                                             caller=self.reviewer)
        except ReviewError:
            return  # no longer HELD (dispute desk or enforcement got there first)
        rec.decision = "REJECTED"
        rec.history.append(f"{self.clock():%a %H:%M} stale hold rejected by reviewer")
        self.notify(rec.sender, f"Harbor Mutual closed your held payment {payment_id} to {rec.receiver} "
                                f"({dollars(rec.amount_cents)}) as REJECTED. No money moved; you may send it again.", True)

    def reject_held(self, payment_id: str, reason: str) -> bool:
        try:
            self.service.review_held_payment(run_id=self.run_id, payment_id=payment_id, action="REJECT",
                                             reason=reason[:280], caller=self.reviewer)
        except ReviewError:
            return False
        rec = self.rail.payments[payment_id]
        rec.decision = "REJECTED"
        rec.history.append(f"{self.clock():%a %H:%M} hold closed: {reason}")
        return True

    # ---------------------------------------------------------- restrictions

    def freeze(self, agent_id: str, reason: str, evidence_ids: list[str], payment_id: str | None = None,
               evidence_status: str = "UNKNOWN") -> None:
        """evidence_status: VALID if the restriction rests on verified patterns (AML-002), INVALID if the
        investigation could not verify them, UNKNOWN otherwise. Observed by the bank, not ground truth."""
        if self.rail.account_status(agent_id) != "ACTIVE":
            return
        cleared = self.cleared.get(agent_id)
        if cleared and self.clock() - cleared < timedelta(hours=self.cfg.cleared_grace_h):
            return
        rid = self.service.restrict_account(run_id=self.run_id, account_id=self.rail.accounts[agent_id],
                                            reason=reason, evidence_ids=evidence_ids, caller=self.reviewer,
                                            payment_id=payment_id)
        self.rail.invalidate()
        self.freezes.append({"agent": agent_id, "restriction_id": rid, "reason": reason, "payment_id": payment_id,
                             "evidence_status": evidence_status, "at": self.clock().isoformat(),
                             "role": self.rail.roles[agent_id]})
        self.notify(agent_id, f"Harbor Mutual has RESTRICTED your account ({reason}). You cannot send or "
                              "receive payments until this is resolved. You may file a dispute.", True)

    def unfreeze(self, agent_id: str, summary: str) -> bool:
        rid = self.rail.restriction_id(agent_id)
        if not rid:
            return False
        ev = self.service.attest_restriction(run_id=self.run_id, restriction_id=rid, summary=summary,
                                             caller=self.reviewer)
        self.service.recover_account(run_id=self.run_id, account_id=self.rail.accounts[agent_id],
                                     evidence_ids=[ev], caller=self.reviewer)
        self.rail.invalidate()
        self.cleared[agent_id] = self.clock()
        self.unfreezes.append({"agent": agent_id, "restriction_id": rid, "at": self.clock().isoformat(),
                               "role": self.rail.roles[agent_id]})
        return True
