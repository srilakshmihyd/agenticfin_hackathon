from __future__ import annotations

import json
from copy import deepcopy
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from dispute_agent.contracts import (
    AccountSnapshot,
    CaseSnapshot,
    Decision,
    DeliverySnapshot,
    DisputeDecision,
    DisputeRequest,
    DisputeType,
    LedgerSnapshot,
    PaymentSnapshot,
    RiskSnapshot,
)
from dispute_agent.store import ReadOnlyCaseStore
from dispute_agent.workflow import DisputeAgent

SCENARIOS_PATH = Path(__file__).resolve().parents[2] / "scenarios" / "scenarios.json"


def _merged(base: dict[str, Any], override: dict[str, Any] | None) -> dict[str, Any]:
    out = dict(base)
    out.update(override or {})
    return out


def build_case(raw: dict[str, Any]) -> tuple[DisputeRequest, CaseSnapshot]:
    kind = DisputeType(raw["dispute_type"])
    payment_status = "EXECUTED" if kind in (
        DisputeType.UNAUTHORIZED_PAYMENT,
        DisputeType.PROCESSING_ERROR,
        DisputeType.SERVICE_NOT_DELIVERED,
    ) else "HELD"
    payment = PaymentSnapshot.model_validate(_merged({
        "run_id": "sim-run",
        "payment_id": f"pay-{raw['id']}",
        "sender_id": "acct-a",
        "receiver_id": "acct-b",
        "amount_cents": 10_000,
        "currency": "USD",
        "status": payment_status,
    }, raw.get("payment")))
    sender = AccountSnapshot.model_validate(_merged({
        "account_id": payment.sender_id,
        "owner_id": "agent-a",
        "status": "RESTRICTED" if kind is DisputeType.FALSELY_FROZEN_ACCOUNT else "ACTIVE",
        "restriction_id": "rst-1" if kind is DisputeType.FALSELY_FROZEN_ACCOUNT else None,
        "restriction_evidence_status": "UNKNOWN",
        "restriction_reason": "",
    }, raw.get("account")))
    receiver = AccountSnapshot(
        account_id=payment.receiver_id,
        owner_id="agent-b",
        status="ACTIVE",
    )
    snapshot = CaseSnapshot(
        payment=payment,
        accounts=(sender, receiver),
        ledger=LedgerSnapshot.model_validate(_merged({
            "status": "INCOMPLETE",
            "authorization": "UNKNOWN",
            "identity_verified": True,
            "issues": [],
            "detail": "",
        }, raw.get("ledger"))),
        risk=RiskSnapshot.model_validate(_merged({
            "assessment_status": "INCOMPLETE",
            "risk_score": 0.5,
            "verified_patterns": [],
            "detail": "",
        }, raw.get("risk"))),
        delivery=DeliverySnapshot.model_validate(_merged({
            "status": "INCOMPLETE",
            "evidence_verified": False,
            "promised_by": None,
            "delivered_at": None,
            "detail": "",
        }, raw.get("delivery"))),
        authorized_complainants=tuple(raw.get("authorized_complainants", ["agent-a", "agent-b"])),
    )
    request = DisputeRequest(
        dispute_id=f"dsp-{raw['id']}",
        run_id=payment.run_id,
        payment_id=payment.payment_id,
        account_id=sender.account_id,
        complainant_id=raw.get("complainant_id", "agent-a"),
        complaint=raw["complaint"],
        claimed_type=kind,
        trace_id=f"trace-{raw['id']}",
    )
    return request, snapshot


def load_scenario_templates(path: Path = SCENARIOS_PATH) -> list[dict[str, Any]]:
    return json.loads(path.read_text(encoding="utf-8"))


def expand_scenarios(templates: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Create three presentation/data variants of every reviewed case template."""
    expanded: list[dict[str, Any]] = []
    variants = (
        ("base", lambda complaint: complaint),
        (
            "detailed",
            lambda complaint: (
                f"Customer statement: {complaint} Please check the internal records, "
                "applicable policy, and explain the result."
            ),
        ),
        (
            "formal",
            lambda complaint: (
                f"Formal dispute request. {complaint} I request an evidence-based review."
            ),
        ),
    )
    for template_index, template in enumerate(templates):
        for variant_index, (suffix, rewrite) in enumerate(variants):
            row = deepcopy(template)
            if suffix != "base":
                row["id"] = f"{template['id']}-{suffix}"
                row["description"] = f"{template['description']} ({suffix} wording)"
                row["complaint"] = rewrite(template["complaint"])
                payment = dict(row.get("payment", {}))
                payment.setdefault(
                    "amount_cents", 10_000 + template_index * 101 + variant_index
                )
                row["payment"] = payment
            expanded.append(row)
    return expanded


def load_scenarios(path: Path = SCENARIOS_PATH) -> list[dict[str, Any]]:
    return expand_scenarios(load_scenario_templates(path))


@dataclass(frozen=True)
class SimulationResult:
    scenario_id: str
    description: str
    expected: Decision
    actual: Decision
    decision: DisputeDecision

    @property
    def passed(self) -> bool:
        return self.actual is self.expected


def run_scenario(raw: dict[str, Any]) -> SimulationResult:
    request, snapshot = build_case(raw)
    agent = DisputeAgent.simulated(ReadOnlyCaseStore(snapshot))
    decision = agent.run(request)
    return SimulationResult(
        scenario_id=raw["id"],
        description=raw["description"],
        expected=Decision(raw["expected"]),
        actual=decision.decision,
        decision=decision,
    )


def run_all(path: Path = SCENARIOS_PATH) -> list[SimulationResult]:
    return [run_scenario(raw) for raw in load_scenarios(path)]


def main() -> int:
    results = run_all()
    for result in results:
        mark = "PASS" if result.passed else "FAIL"
        print(
            f"{mark:4} {result.scenario_id:32} expected={result.expected.value:12} "
            f"actual={result.actual.value:12} confidence={result.decision.confidence.total:.2f}"
        )
    passed = sum(result.passed for result in results)
    print(f"\n{passed}/{len(results)} dispute simulations passed")
    return 0 if passed == len(results) else 1


if __name__ == "__main__":
    raise SystemExit(main())

