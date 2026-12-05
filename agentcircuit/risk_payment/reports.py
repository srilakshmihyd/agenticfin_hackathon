"""Investigation reports and enforcement.

A model writes the report. This module decides whether to trust it:
- every finding must cite evidence issued in this investigation, and policies
  that exist in the catalog;
- enforcement (AML-002 narrow rejection) needs two distinct internal patterns,
  each backed by VERIFIED internal evidence and confirmed again by an
  independent deterministic re-assessment.

The model's recommendation is recorded but never enforced by itself. ML
scores, similarity and external research are UNVERIFIED and never count
toward enforcement.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from typing import Any, Callable, Literal, Optional

from pydantic import BaseModel, ConfigDict, Field, ValidationError

from agentcircuit.contracts import Evidence, EvidenceSource, EvidenceStatus
from agentcircuit.risk_payment.policy import NO_POLICY, POLICY_CATALOG, POLICY_EVIDENCE, policy_requirement

MIN_VERIFIED_PATTERNS = 2


class Finding(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    pattern: str = Field(min_length=1, max_length=64)
    statement: str = Field(default="", max_length=1_000)
    evidence_ids: list[str] = Field(min_length=1, max_length=20)
    policy_ids: list[str] = Field(min_length=1, max_length=10)


class InvestigationReport(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    summary: str = Field(max_length=2_000)
    findings: list[Finding] = Field(default_factory=list, max_length=20)
    recommendation: Literal["MAINTAIN_HOLD", "REJECT", "NO_ACTION"]


@dataclass
class ReportValidation:
    report: Optional[InvestigationReport]
    errors: list[str] = field(default_factory=list)

    @property
    def passed(self) -> bool:
        return self.report is not None and not self.errors


def validate_report(raw: Optional[str], issued: dict[str, Evidence]) -> ReportValidation:
    if not raw:
        return ReportValidation(None, ["report is empty"])
    text = raw.strip()
    if text.startswith("```") and text.endswith("```"):  # a single fenced block
        text = text[3:-3]
        text = text[4:] if text.startswith("json") else text
    try:
        data = json.loads(text)
    except json.JSONDecodeError:
        return ReportValidation(None, ["report is not valid JSON"])
    try:
        report = InvestigationReport.model_validate(data)
    except ValidationError as exc:
        return ReportValidation(None, [f"report schema: {e['loc']} {e['msg']}" for e in exc.errors()][:10])
    errors: list[str] = []
    for i, f in enumerate(report.findings):
        for ev_id in f.evidence_ids:
            if ev_id not in issued:
                errors.append(f"finding {i} cites evidence that was not issued: {ev_id}")
        if NO_POLICY in f.policy_ids:
            if len(f.policy_ids) > 1:
                errors.append(f"finding {i} combines {NO_POLICY} with policy IDs; use one or the other")
            continue
        tools = {issued[e].tool for e in f.evidence_ids if e in issued}
        for pid in f.policy_ids:
            if pid not in POLICY_CATALOG:
                errors.append(f"finding {i} cites unknown policy: {pid}")
            elif tools and not all(tools & group for group in POLICY_EVIDENCE[pid]):
                errors.append(f"finding {i} cites {pid} but its evidence ({', '.join(sorted(tools))}) cannot "
                              f"support it; {pid} needs evidence from {policy_requirement(pid)}. "
                              f"Cite a policy that fits, or {NO_POLICY} if the finding only reports facts")
    return ReportValidation(report, errors)


@dataclass(frozen=True)
class EnforcementOutcome:
    action: Literal["REJECT", "MAINTAIN_HOLD"]
    rule_id: str
    reason_code: str
    reason: str
    verified_patterns: tuple[str, ...] = ()
    evidence_ids: tuple[str, ...] = ()
    agent_ids: tuple[str, ...] = ()


def decide_enforcement(
    validation: ReportValidation,
    issued: dict[str, Evidence],
    reverify: Callable[[], set[str]],
) -> EnforcementOutcome:
    """Deterministic enforcement. ``reverify`` independently recomputes the
    detector patterns for the payment and returns their names."""
    hold = lambda why, code="INSUFFICIENT_VERIFIED_EVIDENCE": EnforcementOutcome(  # noqa: E731
        action="MAINTAIN_HOLD", rule_id="AML-001", reason_code=code, reason=why
    )
    if not validation.passed or validation.report is None:
        return hold("report failed validation; payment stays HELD")

    supported: dict[str, list[Evidence]] = {}
    for f in validation.report.findings:
        backing = [
            issued[e]
            for e in f.evidence_ids
            if issued[e].source is EvidenceSource.INTERNAL
            and issued[e].status is EvidenceStatus.VERIFIED
            and issued[e].pattern == f.pattern
        ]
        if backing:
            supported.setdefault(f.pattern, []).extend(backing)
    if len(supported) < MIN_VERIFIED_PATTERNS:
        return hold(f"{len(supported)} verified internal pattern(s); AML-002 needs {MIN_VERIFIED_PATTERNS}")

    confirmed = reverify()
    verified = sorted(p for p in supported if p in confirmed)
    if len(verified) < MIN_VERIFIED_PATTERNS:
        return hold("independent re-assessment did not confirm enough patterns")

    ev_ids = tuple(sorted({e.evidence_id for p in verified for e in supported[p]}))
    agents = tuple(sorted({a for p in verified for e in supported[p] for a in e.data.get("agent_ids", [])}))
    return EnforcementOutcome(
        action="REJECT",
        rule_id="AML-002",
        reason_code="VERIFIED_PATTERNS",
        reason=f"independently verified internal patterns: {', '.join(verified)}",
        verified_patterns=tuple(verified),
        evidence_ids=ev_ids,
        agent_ids=agents,
    )
