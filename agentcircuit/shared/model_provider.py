"""Model providers for the investigator.

LiteLLM is the only live transport. The mock model is explicit, offline and
deterministic; it is never selected implicitly when a live call fails.

Model output is advisory. Nothing a model says is enforced without
deterministic validation (see reports.py).
"""

from __future__ import annotations

import json
import os
from dataclasses import dataclass, field
from typing import Any, Optional, Protocol


class ModelError(RuntimeError):
    pass


@dataclass(frozen=True)
class ToolCall:
    id: str
    name: str
    arguments: dict[str, Any]


@dataclass(frozen=True)
class ModelResponse:
    content: Optional[str]
    tool_calls: tuple[ToolCall, ...] = ()
    input_tokens: int = 0
    output_tokens: int = 0
    model: str = ""

    @property
    def total_tokens(self) -> int:
        return self.input_tokens + self.output_tokens


class ModelProvider(Protocol):
    name: str

    def complete(
        self, messages: list[dict[str, Any]], tools: list[dict[str, Any]], *, timeout_s: float
    ) -> ModelResponse: ...


class LiteLLMProvider:
    """Live transport through LiteLLM. Credentials come from the environment
    LiteLLM already reads (e.g. DEEPSEEK_API_KEY); they are never logged."""

    def __init__(self, model: str, *, temperature: float = 0.0, max_tokens: int = 2048) -> None:
        self.name = f"litellm:{model}"
        self.model = model
        self.temperature = temperature
        self.max_tokens = max_tokens

    def complete(self, messages, tools, *, timeout_s: float) -> ModelResponse:
        try:
            import litellm
        except ImportError as exc:
            raise ModelError("litellm is not installed") from exc
        try:
            resp = litellm.completion(
                model=self.model,
                messages=messages,
                tools=tools or None,
                temperature=self.temperature,
                max_tokens=self.max_tokens,
                timeout=timeout_s,
            )
        except Exception as exc:  # transport errors surface as ModelError
            raise ModelError(f"{type(exc).__name__}: model call failed") from exc
        choice = resp.choices[0].message
        calls = []
        for tc in getattr(choice, "tool_calls", None) or []:
            try:
                args = json.loads(tc.function.arguments or "{}")
            except json.JSONDecodeError:
                args = {"__invalid_json__": True}
            calls.append(ToolCall(id=tc.id, name=tc.function.name, arguments=args))
        usage = getattr(resp, "usage", None)
        return ModelResponse(
            content=choice.content,
            tool_calls=tuple(calls),
            input_tokens=getattr(usage, "prompt_tokens", 0) or 0,
            output_tokens=getattr(usage, "completion_tokens", 0) or 0,
            model=self.model,
        )


@dataclass
class MockModelProvider:
    """Offline, deterministic investigator model.

    Turn 1: asks for the internal tools. Turn 2+: writes a report that cites
    the evidence IDs it was given. Set ``script`` to override responses.
    """

    name: str = "mock"
    script: Optional[list[ModelResponse]] = None
    calls: int = field(default=0)

    def complete(self, messages, tools, *, timeout_s: float) -> ModelResponse:
        self.calls += 1
        if self.script is not None:
            if not self.script:
                raise ModelError("mock script exhausted")
            return self.script.pop(0)
        context = json.loads(messages[1]["content"]) if len(messages) > 1 else {}
        tool_results = [m for m in messages if m.get("role") == "tool"]
        if not tool_results and context.get("target_kind") and not context.get("payment_id"):
            calls = [ToolCall(id="c1", name="get_run_overview", arguments={})]
            if context.get("account_id"):
                calls.append(ToolCall(id="c2", name="get_account", arguments={"account_id": context["account_id"]}))
            return ModelResponse(content=None, tool_calls=tuple(calls), input_tokens=50, output_tokens=20, model="mock")
        if not tool_results:
            pid = context.get("payment_id", "")
            calls = [
                ToolCall(id="c1", name="get_payment", arguments={"payment_id": pid}),
                ToolCall(id="c2", name="run_detectors", arguments={"payment_id": pid}),
            ]
            available = {t["function"]["name"] for t in tools}
            if "ml_fraud_score" in available and context.get("sender_account_id"):
                calls.append(
                    ToolCall(
                        id="c3",
                        name="ml_fraud_score",
                        arguments={"account_id": context["sender_account_id"]},
                    )
                )
            return ModelResponse(content=None, tool_calls=tuple(calls), input_tokens=50, output_tokens=20, model="mock")
        findings = []
        for msg in tool_results:
            body = json.loads(msg["content"])
            for ev in body.get("evidence", []):
                if ev.get("pattern"):
                    findings.append(
                        {
                            "pattern": ev["pattern"],
                            "evidence_ids": [ev["evidence_id"]],
                            "policy_ids": ["AML-001"],
                            "statement": ev.get("summary", ""),
                        }
                    )
        if context.get("target_kind") and not context.get("payment_id"):
            recommendation = "NO_ACTION"
        else:
            recommendation = "REJECT" if len({f["pattern"] for f in findings}) >= 2 else "MAINTAIN_HOLD"
        report = {
            "summary": f"{len(findings)} pattern finding(s) from internal detectors.",
            "findings": findings,
            "recommendation": recommendation,
        }
        return ModelResponse(content=json.dumps(report), input_tokens=80, output_tokens=60, model="mock")


def create_model_provider(name: Optional[str] = None) -> ModelProvider:
    """AGENTCIRCUIT_MODEL=mock | litellm:<model-id>. No implicit default to a
    live model and no silent fallback from live to mock."""
    name = name or os.environ.get("AGENTCIRCUIT_MODEL", "")
    if name == "mock":
        return MockModelProvider()
    if name.startswith("litellm:") and len(name) > len("litellm:"):
        return LiteLLMProvider(name.split(":", 1)[1])
    raise ModelError("set AGENTCIRCUIT_MODEL to 'mock' or 'litellm:<model>'")
