from __future__ import annotations

import json
import os
import time
from pathlib import Path
from typing import Any, Optional, TypedDict

from langgraph.checkpoint.memory import MemorySaver
from langgraph.graph import END, START, StateGraph

from dispute_agent.contracts import (
    ConfidenceBreakdown,
    DisputeAnalysis,
    DisputeDecision,
    DisputeRequest,
    DisputeType,
    ToolResult,
)
from dispute_agent.decision import decide
from dispute_agent.model import (
    LLMError,
    LLMProvider,
    SimulatedLLMProvider,
    production_llm_provider,
)
from dispute_agent.observability import AgentTrace, JsonlTraceSink, TraceSink
from dispute_agent.policy import (
    PolicyError,
    PolicyRetriever,
    SimulatedCogneePolicyRetriever,
    production_policy_retriever,
)
from dispute_agent.scoring import calculate_confidence
from dispute_agent.store import CaseNotFound, ReadOnlyCaseStore
from dispute_agent.tools import ToolContext, ToolError, ToolRegistry

SYSTEM_PROMPT = (
    "You are a read-only payment dispute investigator. "
    "Use every available tool, including Cognee policy search. Return JSON only with: "
    "dispute_type, summary, facts, evidence_ids, policy_ids, recommendation. "
    "Cite only IDs returned by tools. You cannot change accounts or move money. "
    "Evidence items marked verified=true are facts supplied by the bank/simulator. "
    "Evaluate those verified facts against the retrieved policy: recommend APPROVE only "
    "when they establish the dispute; otherwise recommend REJECT. "
    "For SERVICE_NOT_DELIVERED, recommend APPROVE when verify_service_delivery returns "
    "status NOT_DELIVERED with evidence_verified true; recommend REJECT when it returns "
    "status DELIVERED with evidence_verified true; otherwise recommend REJECT. "
    "There is no escalation outcome: insufficient or conflicting evidence must be REJECT."
)


class DisputeState(TypedDict, total=False):
    request: dict[str, Any]
    dispute_type: str
    messages: list[dict[str, Any]]
    pending_calls: list[dict[str, Any]]
    tool_results: dict[str, dict[str, Any]]
    analysis: Optional[dict[str, Any]]
    confidence: dict[str, Any]
    decision: dict[str, Any]
    validation_errors: list[str]
    workflow_errors: list[str]
    citations_valid: bool
    corrections: int
    steps: int


class DisputeAgent:
    """LangGraph dispute workflow with mandatory LLM and Cognee interfaces."""

    def __init__(
        self,
        *,
        store: ReadOnlyCaseStore,
        llm: LLMProvider,
        cognee: PolicyRetriever,
        checkpointer: Any | None = None,
        max_steps: int = 16,
        trace_sink: TraceSink | None = None,
    ) -> None:
        self.store = store
        self.llm = llm
        self.cognee = cognee
        self.registry = ToolRegistry()
        self.max_steps = max_steps
        self.trace_sink = trace_sink
        self.last_trace: AgentTrace | None = None
        self.graph = self._build().compile(checkpointer=checkpointer or MemorySaver())

    @classmethod
    def simulated(cls, store: ReadOnlyCaseStore) -> "DisputeAgent":
        """Offline tests only: simulates both mandatory integrations."""
        return cls(store=store, llm=SimulatedLLMProvider(), cognee=SimulatedCogneePolicyRetriever())

    @classmethod
    def production(cls, store: ReadOnlyCaseStore) -> "DisputeAgent":
        """Live factory. Startup fails unless both the LLM and Cognee are configured."""
        trace_path = os.environ.get("DISPUTE_TRACE_PATH", "")
        sink = JsonlTraceSink(Path(trace_path)) if trace_path else None
        return cls(
            store=store,
            llm=production_llm_provider(),
            cognee=production_policy_retriever(),
            trace_sink=sink,
        )

    def _request(self, state: DisputeState) -> DisputeRequest:
        return DisputeRequest.model_validate(state["request"])

    def _kind(self, state: DisputeState) -> DisputeType:
        return DisputeType(state["dispute_type"])

    def _classify(self, state: DisputeState) -> dict[str, Any]:
        errors = list(state.get("workflow_errors", []))
        try:
            kind = self.llm.classify(state["request"], timeout_s=20.0)
        except LLMError as exc:
            claimed = state["request"].get("claimed_type")
            kind = DisputeType(claimed) if claimed else DisputeType.UNAUTHORIZED_PAYMENT
            errors.append(f"LLM classification failed: {exc}")
        return {"dispute_type": kind.value, "workflow_errors": errors, "steps": 1}

    def _validate(self, state: DisputeState) -> dict[str, Any]:
        request = self._request(state)
        errors: list[str] = []
        try:
            if request.payment_id is not None:
                self.store.payment(request.run_id, request.payment_id)
            if request.account_id is not None:
                self.store.account_by_id(request.run_id, request.account_id)
            if not self.store.is_authorized_complainant(
                request.run_id, request.payment_id, request.complainant_id
            ):
                errors.append("complainant is not authorized for this dispute")
        except CaseNotFound:
            errors.append("payment or account not found in this run")
        request_for_model = request.model_dump(mode="json")
        request_for_model["claimed_type"] = self._kind(state).value
        messages = [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": json.dumps(request_for_model)},
        ]
        return {
            "validation_errors": errors,
            "messages": messages,
            "pending_calls": [],
            "tool_results": {},
            "steps": state.get("steps", 0) + 1,
        }

    @staticmethod
    def _after_validate(state: DisputeState) -> str:
        return "score" if state.get("validation_errors") else "llm"

    def _llm(self, state: DisputeState) -> dict[str, Any]:
        steps = state.get("steps", 0) + 1
        if steps > self.max_steps:
            return {"steps": steps, "workflow_errors": ["workflow step budget exhausted"]}
        try:
            response = self.llm.complete(state["messages"], self.registry.schemas(), timeout_s=45.0)
        except LLMError as exc:
            return {"steps": steps, "workflow_errors": [f"LLM analysis failed: {exc}"]}
        messages = list(state["messages"])
        assistant: dict[str, Any] = {"role": "assistant", "content": response.content}
        pending = [call.model_dump(mode="json") for call in response.tool_calls]
        # Evidence collection is mandatory. If the model omits a required tool,
        # add the missing read-only call before accepting any final report.
        completed = set(state.get("tool_results", {}))
        requested = {call["name"] for call in pending}
        request = self._request(state)
        required: list[tuple[str, dict[str, Any]]] = []
        if request.payment_id is not None:
            required.extend((
                ("get_payment", {"payment_id": request.payment_id}),
                ("verify_ledger", {"payment_id": request.payment_id}),
                ("get_risk_evidence", {"payment_id": request.payment_id}),
                ("verify_service_delivery", {"payment_id": request.payment_id}),
            ))
        if request.account_id is not None:
            required.append(("get_account_status", {"account_id": request.account_id}))
        required.extend((
            ("get_uploaded_evidence", {"dispute_id": request.dispute_id}),
            ("search_policy", {"dispute_type": self._kind(state).value}),
        ))
        for index, (name, arguments) in enumerate(required, start=1):
            if name not in completed and name not in requested:
                pending.append({
                    "call_id": f"required-{steps}-{index}",
                    "name": name,
                    "arguments": arguments,
                })
        if pending:
            assistant["tool_calls"] = [
                {
                    "id": call["call_id"],
                    "type": "function",
                    "function": {"name": call["name"], "arguments": json.dumps(call["arguments"])},
                }
                for call in pending
            ]
        messages.append(assistant)
        update: dict[str, Any] = {"messages": messages, "pending_calls": pending, "steps": steps}
        if not pending:
            results = {
                name: ToolResult.model_validate(value)
                for name, value in state.get("tool_results", {}).items()
            }
            issued_evidence = {ev for result in results.values() for ev in result.evidence_ids}
            issued_policies = {pid for result in results.values() for pid in result.policy_ids}
            analysis = None
            try:
                raw = response.content or ""
                start, end = raw.find("{"), raw.rfind("}")
                blob = raw[start:end + 1] if start >= 0 and end > start else raw
                analysis = DisputeAnalysis.model_validate_json(blob)
            except Exception:
                analysis = None
            valid = bool(analysis) and (
                bool(analysis.evidence_ids)
                and bool(analysis.policy_ids)
                and set(analysis.evidence_ids).issubset(issued_evidence)
                and set(analysis.policy_ids).issubset(issued_policies)
            )
            if valid and analysis is not None:
                update["analysis"] = analysis.model_dump(mode="json")
            elif state.get("corrections", 0) < 1:
                messages.append({
                    "role": "user",
                    "content": json.dumps({
                        "instruction": "Return JSON only. Rewrite the report using exactly the schema and issued IDs below.",
                        "schema": {
                            "dispute_type": self._kind(state).value,
                            "summary": "string",
                            "facts": ["string"],
                            "evidence_ids": ["issued evidence ID"],
                            "policy_ids": ["issued policy ID"],
                            "recommendation": "APPROVE or REJECT",
                        },
                        "available_evidence_ids": sorted(issued_evidence),
                        "available_policy_ids": sorted(issued_policies),
                    }),
                })
                update.update(messages=messages, analysis=None, corrections=1)
            else:
                update["workflow_errors"] = ["LLM report is invalid or has invalid citations"]
                update["analysis"] = None
        return update

    @staticmethod
    def _after_llm(state: DisputeState) -> str:
        if state.get("workflow_errors"):
            return "score"
        if state.get("pending_calls"):
            return "tools"
        return "score" if state.get("analysis") else "llm"

    def _tools(self, state: DisputeState) -> dict[str, Any]:
        pending = list(state.get("pending_calls", []))
        call, rest = pending[0], pending[1:]
        request = self._request(state)
        context = ToolContext(request=request, store=self.store, policies=self.cognee)
        messages = list(state["messages"])
        results = dict(state.get("tool_results", {}))
        try:
            result = self.registry.call(context, call["name"], call["arguments"])
            results[result.tool] = result.model_dump(mode="json")
            content = result.model_dump_json()
        except (ToolError, PolicyError) as exc:
            content = json.dumps({"error": str(exc)})
        messages.append({
            "role": "tool",
            "tool_call_id": call["call_id"],
            "name": call["name"],
            "content": content,
        })
        return {
            "messages": messages,
            "pending_calls": rest,
            "tool_results": results,
            "steps": state.get("steps", 0) + 1,
        }

    @staticmethod
    def _after_tools(state: DisputeState) -> str:
        return "tools" if state.get("pending_calls") else "llm"

    def _score(self, state: DisputeState) -> dict[str, Any]:
        results = {name: ToolResult.model_validate(value) for name, value in state.get("tool_results", {}).items()}
        analysis = DisputeAnalysis.model_validate(state["analysis"]) if state.get("analysis") else None
        issued_evidence = {ev for result in results.values() for ev in result.evidence_ids}
        issued_policies = {pid for result in results.values() for pid in result.policy_ids}
        citations_valid = bool(analysis) and set(analysis.evidence_ids).issubset(issued_evidence) \
            and set(analysis.policy_ids).issubset(issued_policies) and bool(analysis.policy_ids)
        confidence = calculate_confidence(
            self._kind(state), results, analysis, citations_valid=citations_valid
        )
        return {
            "citations_valid": citations_valid,
            "confidence": confidence.model_dump(mode="json"),
            "steps": state.get("steps", 0) + 1,
        }

    def _decide(self, state: DisputeState) -> dict[str, Any]:
        request = self._request(state)
        results = {name: ToolResult.model_validate(value) for name, value in state.get("tool_results", {}).items()}
        analysis = DisputeAnalysis.model_validate(state["analysis"]) if state.get("analysis") else None
        confidence = ConfidenceBreakdown.model_validate(state["confidence"])
        validation_errors = tuple(state.get("validation_errors", []))
        workflow_errors = tuple(state.get("workflow_errors", []))
        decision = decide(
            request,
            self._kind(state),
            results,
            analysis,
            confidence,
            validation_errors=validation_errors,
            citations_valid=state.get("citations_valid", False) and not workflow_errors,
        )
        return {"decision": decision.model_dump(mode="json"), "steps": state.get("steps", 0) + 1}

    def _build(self) -> StateGraph:
        graph = StateGraph(DisputeState)
        graph.add_node("classify", self._classify)
        graph.add_node("validate", self._validate)
        graph.add_node("llm", self._llm)
        graph.add_node("tools", self._tools)
        graph.add_node("score", self._score)
        graph.add_node("decide", self._decide)
        graph.add_edge(START, "classify")
        graph.add_edge("classify", "validate")
        graph.add_conditional_edges("validate", self._after_validate, ["llm", "score"])
        graph.add_conditional_edges("llm", self._after_llm, ["llm", "tools", "score"])
        graph.add_conditional_edges("tools", self._after_tools, ["tools", "llm"])
        graph.add_edge("score", "decide")
        graph.add_edge("decide", END)
        return graph

    def run(self, request: DisputeRequest) -> DisputeDecision:
        started = time.monotonic()
        state = self.graph.invoke(
            {"request": request.model_dump(mode="json"), "steps": 0},
            {"configurable": {"thread_id": request.dispute_id}, "recursion_limit": self.max_steps + 10},
        )
        decision = DisputeDecision.model_validate(state["decision"])
        results = {
            name: ToolResult.model_validate(value)
            for name, value in state.get("tool_results", {}).items()
        }
        evidence_ids = sorted(
            {item for result in results.values() for item in result.evidence_ids}
        )
        policy_ids = sorted(
            {item for result in results.values() for item in result.policy_ids}
        )
        trace = AgentTrace(
            trace_id=request.trace_id or request.dispute_id,
            dispute_id=request.dispute_id,
            llm_provider=self.llm.name,
            policy_provider=self.cognee.name,
            embedding=str(getattr(self.cognee, "embedding_identity", "simulated")),
            duration_ms=round((time.monotonic() - started) * 1_000, 3),
            steps=int(state.get("steps", 0)),
            llm_turns=sum(
                1 for message in state.get("messages", []) if message.get("role") == "assistant"
            ),
            tool_calls=tuple(results),
            evidence_ids=tuple(evidence_ids),
            policy_ids=tuple(policy_ids),
            citations_valid=bool(state.get("citations_valid", False)),
            confidence=decision.confidence,
            decision=decision.decision,
            validation_errors=tuple(state.get("validation_errors", [])),
            workflow_errors=tuple(state.get("workflow_errors", [])),
            corrections=int(state.get("corrections", 0)),
        )
        self.last_trace = trace
        if self.trace_sink is not None:
            try:
                self.trace_sink.emit(trace)
            except OSError:
                # An unavailable log destination must not change a dispute outcome.
                pass
        return decision
