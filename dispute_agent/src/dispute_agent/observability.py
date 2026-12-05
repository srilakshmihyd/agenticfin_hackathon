from __future__ import annotations

import json
import threading
from pathlib import Path
from typing import Protocol

from pydantic import BaseModel, ConfigDict, Field

from dispute_agent.contracts import ConfidenceBreakdown, Decision


class AgentTrace(BaseModel):
    """Secret-free audit/observability record for one dispute run."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    trace_id: str
    dispute_id: str
    llm_provider: str
    policy_provider: str
    embedding: str
    duration_ms: float = Field(ge=0)
    steps: int = Field(ge=0)
    llm_turns: int = Field(ge=0)
    tool_calls: tuple[str, ...]
    evidence_ids: tuple[str, ...]
    policy_ids: tuple[str, ...]
    citations_valid: bool
    confidence: ConfidenceBreakdown
    decision: Decision
    validation_errors: tuple[str, ...] = ()
    workflow_errors: tuple[str, ...] = ()
    corrections: int = Field(default=0, ge=0)


class TraceSink(Protocol):
    def emit(self, trace: AgentTrace) -> None: ...


class JsonlTraceSink:
    """Append-only JSONL sink suitable for local demos and log collectors."""

    def __init__(self, path: Path) -> None:
        self.path = path
        self._lock = threading.Lock()

    def emit(self, trace: AgentTrace) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        line = json.dumps(trace.model_dump(mode="json"), sort_keys=True) + "\n"
        with self._lock, self.path.open("a", encoding="utf-8") as handle:
            handle.write(line)
