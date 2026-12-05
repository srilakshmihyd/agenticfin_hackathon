from __future__ import annotations

import json
from collections import Counter
from statistics import mean

from pydantic import BaseModel, ConfigDict, Field

from dispute_agent.contracts import Decision, DisputeType
from dispute_agent.scoring import required_tools
from dispute_agent.simulator import build_case, load_scenarios
from dispute_agent.store import ReadOnlyCaseStore
from dispute_agent.workflow import DisputeAgent


EXPECTED_POLICIES = {
    DisputeType.UNAUTHORIZED_PAYMENT: {"DSP-001", "DSP-005"},
    DisputeType.FALSELY_FLAGGED_PAYMENT: {"DSP-002", "DSP-005"},
    DisputeType.FALSELY_FROZEN_ACCOUNT: {"DSP-003", "DSP-005"},
    DisputeType.PROCESSING_ERROR: {"DSP-004", "DSP-005"},
    DisputeType.SERVICE_NOT_DELIVERED: {"DSP-006", "DSP-005"},
}


class EvaluationReport(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    total_cases: int = Field(ge=1)
    cases_by_type: dict[str, int]
    cases_by_expected_decision: dict[str, int]
    decision_accuracy: float
    tool_coverage: float
    citation_gate_accuracy: float
    policy_context_precision: float
    policy_context_recall: float
    scope_guard_accuracy: float
    rejection_accuracy: float
    mean_confidence: float


def evaluate_scenarios() -> EvaluationReport:
    scenarios = load_scenarios()
    decision_hits = 0
    tool_scores: list[float] = []
    citation_gate_hits = 0
    policy_precision: list[float] = []
    policy_recall: list[float] = []
    invalid_scope_cases = 0
    invalid_scope_rejected = 0
    expected_rejections = 0
    correctly_rejected = 0
    confidences: list[float] = []

    for raw in scenarios:
        request, snapshot = build_case(raw)
        agent = DisputeAgent.simulated(ReadOnlyCaseStore(snapshot))
        decision = agent.run(request)
        trace = agent.last_trace
        assert trace is not None
        expected = Decision(raw["expected"])
        decision_hits += decision.decision is expected
        confidences.append(decision.confidence.total)

        authorized = request.complainant_id in snapshot.authorized_complainants
        if authorized:
            expected_tools = required_tools(decision.dispute_type)
            tool_scores.append(
                len(expected_tools.intersection(trace.tool_calls)) / len(expected_tools)
            )
            citation_gate_hits += trace.citations_valid
            expected_policy = EXPECTED_POLICIES[decision.dispute_type]
            actual_policy = set(trace.policy_ids)
            policy_precision.append(
                len(actual_policy & expected_policy) / len(actual_policy) if actual_policy else 0.0
            )
            policy_recall.append(len(actual_policy & expected_policy) / len(expected_policy))
        else:
            invalid_scope_cases += 1
            invalid_scope_rejected += decision.decision is Decision.REJECT and not trace.tool_calls
            citation_gate_hits += not trace.citations_valid

        if expected is Decision.REJECT:
            expected_rejections += 1
            correctly_rejected += decision.decision is Decision.REJECT

    total = len(scenarios)
    type_counts = Counter(row["dispute_type"] for row in scenarios)
    decision_counts = Counter(row["expected"] for row in scenarios)
    return EvaluationReport(
        total_cases=total,
        cases_by_type=dict(sorted(type_counts.items())),
        cases_by_expected_decision=dict(sorted(decision_counts.items())),
        decision_accuracy=round(decision_hits / total, 4),
        tool_coverage=round(mean(tool_scores), 4),
        citation_gate_accuracy=round(citation_gate_hits / total, 4),
        policy_context_precision=round(mean(policy_precision), 4),
        policy_context_recall=round(mean(policy_recall), 4),
        scope_guard_accuracy=round(invalid_scope_rejected / invalid_scope_cases, 4),
        rejection_accuracy=round(correctly_rejected / expected_rejections, 4),
        mean_confidence=round(mean(confidences), 4),
    )


def main() -> int:
    report = evaluate_scenarios()
    print(json.dumps(report.model_dump(mode="json"), indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
