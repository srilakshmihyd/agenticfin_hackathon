"""Append-only audit event log.

One JSON event per line, never edited. The dashboard and the UI trace only
read this file; they never call pipeline code or a model.

Event shape follows the team logging agreement (see messags.md):
- run_id and seed on every event, so recorded and live runs can be told apart.
- seq is a per-process counter, which keeps the order deterministic when two
  events share a nanosecond.
- start_ns/end_ns come from perf_counter_ns and are only valid within one
  span. recorded_at_ns (wall clock) is the cross-component timestamp.
- Money is integer cents.
- event_type, decision and reason_code are Literals, so a typo fails
  immediately.
- Credentials are redacted. Prompts and private reasoning are stripped by
  default.

Writes are serialised with a threading.Lock plus a filelock.FileLock (which
works on Windows, unlike fcntl).
"""

from __future__ import annotations

import contextvars
import itertools
import json
import os
import re
import threading
import time
import uuid
from pathlib import Path
from typing import Any, Callable, Iterator, Literal, Optional, get_args

from pydantic import BaseModel, ConfigDict, Field, StrictInt

EventType = Literal[
    # simulator
    "transaction.sent",
    "ground_truth.label",
    # risk & payment
    "transaction.received",
    "risk.decision",
    "risk.resolution",
    "ledger.transfer",
    "hold.enqueued",
    "hold.lease",
    "investigation.node",
    "investigation.tool",
    "investigation.report",
    "enforcement.decision",
    "review.decision",
    "account.restricted",
    "account.recovered",
    # dispute
    "qwen.call",
    "dispute.final_decision",
    # everyone
    "run.summary",
]

DecisionValue = Literal[
    # risk & payment
    "APPROVED",
    "REJECTED",
    "HELD",
    "MAINTAIN_HOLD",
    "RESTRICTED",
    "RECOVERED",
    "RECEIVED",
    "ENQUEUED",
    "LEASED",
    "LEASE_LOST",
    "COMPLETED",
    "FAILED",
    "SKIPPED",
    "INVESTIGATION_COMPLETE",
    "INVESTIGATION_INCOMPLETE",
    # dispute
    "validation_passed",
    "validation_failed",
    "approve_dispute",
    "reject_dispute",
    "unfreeze_account",
    "keep_frozen",
    "refund_payment",
    "human_review",
    # simulator / summary
    "SENT",
    "LABEL",
    "SUMMARY",
]

ReasonCode = Literal[
    "OK",
    "LOW_RISK",
    "INSUFFICIENT_FUNDS",
    "ACCOUNT_INACTIVE",
    "CURRENCY_MISMATCH",
    "PER_PAYMENT_LIMIT",
    "DAILY_LIMIT",
    "UNKNOWN_ACCOUNT",
    "RISK_HOLD",
    "ANALYSIS_INCOMPLETE",
    "CYCLE_DETECTED",
    "FAN_IN",
    "FAN_OUT",
    "VELOCITY",
    "RAPID_MOVEMENT",
    "REPEATED_VIOLATIONS",
    "FLAGGED_RELATIONSHIP",
    "VERIFIED_PATTERNS",
    "INSUFFICIENT_VERIFIED_EVIDENCE",
    "REVIEWER_ACTION",
    "RESTRICTION_ATTESTED",
    "LEASE_EXPIRED",
    "BUDGET_EXHAUSTED",
    "NODE_ERROR",
    "TOOL_ERROR",
    "SUMMARY",
    # dispute
    "QWEN_RESPONSE_VALID",
    "QWEN_RESPONSE_INVALID",
    "EVIDENCE_LEDGER_MISMATCH",
    # simulator
    "GROUND_TRUTH",
    "SENT",
]

# A transaction's single final decision is the one terminal event:
# - risk.decision with APPROVED or REJECTED, or
# - risk.resolution (REJECTED after a hold).
# risk.decision with HELD is NOT terminal: a held payment stays open until a
# reviewer or AML-002 rejects it. It is never released.
TERMINAL_EVENT_TYPES: frozenset[str] = frozenset({"risk.decision", "risk.resolution"})
TERMINAL_DECISIONS: frozenset[str] = frozenset({"APPROVED", "REJECTED"})

_SECRET_KEY_RE = re.compile(
    r"(api[_-]?key|authorization|auth[_-]?header|token|secret|password|passwd|cookie|credential|bearer)",
    re.I,
)
_SECRET_VALUE_RE = re.compile(
    r"(Bearer\s+[A-Za-z0-9._\-]+|sk-[A-Za-z0-9_\-]{8,}|mongodb(\+srv)?://[^@\s]+@)", re.I
)
_PRIVATE_KEYS = frozenset(
    {"prompt", "prompts", "messages", "system_prompt", "reasoning", "thinking", "chain_of_thought"}
)
REDACTED = "[REDACTED]"


def redact(value: Any, *, strip_prompts: bool = True, _depth: int = 0) -> Any:
    """Remove credentials (always) and prompts/private reasoning (by default)."""
    if _depth > 20:
        return "[TRUNCATED]"
    if isinstance(value, dict):
        out: dict[str, Any] = {}
        for k, v in value.items():
            key = str(k)
            if _SECRET_KEY_RE.search(key):
                out[key] = REDACTED
            elif strip_prompts and key.lower() in _PRIVATE_KEYS:
                out[key] = "[OMITTED]"
            else:
                out[key] = redact(v, strip_prompts=strip_prompts, _depth=_depth + 1)
        return out
    if isinstance(value, (list, tuple)):
        return [redact(v, strip_prompts=strip_prompts, _depth=_depth + 1) for v in value]
    if isinstance(value, str):
        return _SECRET_VALUE_RE.sub(REDACTED, value)
    return value


class Event(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    run_id: str
    seed: Optional[int] = None
    seq: StrictInt
    pid: StrictInt
    recorded_at_ns: StrictInt
    event_type: EventType
    trace_id: str
    span_id: str
    parent_span_id: Optional[str] = None
    component: str
    agent_ids: list[str] = Field(default_factory=list)
    transaction_id: Optional[str] = None
    dispute_id: Optional[str] = None
    investigation_id: Optional[str] = None
    decision: DecisionValue
    reason_code: ReasonCode
    reason: str = ""
    rule_id: Optional[str] = None
    sender_id: Optional[str] = None
    receiver_id: Optional[str] = None
    amount_cents: Optional[StrictInt] = None
    attempt: Optional[StrictInt] = None
    start_ns: Optional[StrictInt] = None
    end_ns: Optional[StrictInt] = None
    terminal: bool = False
    data: dict[str, Any] = Field(default_factory=dict)


# ------------------------------------------------------------------------ sinks

_seq = itertools.count(1)
_seq_lock = threading.Lock()
_write_lock = threading.Lock()
_memory_sinks: list[list[dict[str, Any]]] = []
_event_hooks: list[Any] = []  # callables(record); must be fast and never raise (see shared/memory.py)


def add_event_hook(fn: Any) -> None:
    with _write_lock:
        if fn not in _event_hooks:
            _event_hooks.append(fn)


def remove_event_hook(fn: Any) -> None:
    with _write_lock:
        if fn in _event_hooks:
            _event_hooks.remove(fn)
_current_trace: contextvars.ContextVar[Optional[str]] = contextvars.ContextVar(
    "agentcircuit_trace", default=None
)


def _log_path() -> Optional[Path]:
    path = os.environ.get("AGENTCIRCUIT_EVENT_LOG")
    return Path(path) if path else None


def _seed() -> Optional[int]:
    raw = os.environ.get("AGENTCIRCUIT_SEED")
    return int(raw) if raw not in (None, "") else None


def new_id() -> str:
    return uuid.uuid4().hex


class capture_events:
    """Context manager that collects emitted events in memory (tests, UI)."""

    def __enter__(self) -> list[dict[str, Any]]:
        self.events: list[dict[str, Any]] = []
        with _write_lock:
            _memory_sinks.append(self.events)
        return self.events

    def __exit__(self, *exc: Any) -> None:
        with _write_lock:
            _memory_sinks.remove(self.events)


def emit(
    *,
    event_type: EventType,
    run_id: str,
    component: str,
    decision: DecisionValue,
    reason_code: ReasonCode,
    trace_id: Optional[str] = None,
    span_id: Optional[str] = None,
    parent_span_id: Optional[str] = None,
    reason: str = "",
    agent_ids: Optional[list[str]] = None,
    data: Optional[dict[str, Any]] = None,
    strip_prompts: bool = True,
    **fields: Any,
) -> dict[str, Any]:
    """Validate and append one event. Returns the stored dict."""
    with _seq_lock:
        seq = next(_seq)
    terminal = event_type in TERMINAL_EVENT_TYPES and decision in TERMINAL_DECISIONS
    event = Event(
        run_id=run_id,
        seed=fields.pop("seed", _seed()),
        seq=seq,
        pid=os.getpid(),
        recorded_at_ns=time.time_ns(),
        event_type=event_type,
        trace_id=trace_id or _current_trace.get() or new_id(),
        span_id=span_id or new_id(),
        parent_span_id=parent_span_id,
        component=component,
        agent_ids=list(agent_ids or []),
        decision=decision,
        reason_code=reason_code,
        reason=redact(reason),
        terminal=terminal,
        data=redact(data or {}, strip_prompts=strip_prompts),
        **fields,
    )
    record = event.model_dump(mode="json")
    line = json.dumps(record, sort_keys=True, separators=(",", ":"))
    path = _log_path()
    with _write_lock:
        if path is not None:
            from filelock import FileLock

            path.parent.mkdir(parents=True, exist_ok=True)
            with FileLock(str(path) + ".lock"):
                with path.open("a", encoding="utf-8") as fh:
                    fh.write(line + "\n")
                    fh.flush()
        for sink in _memory_sinks:
            sink.append(record)
        for hook in list(_event_hooks):
            try:
                hook(record)
            except Exception:  # a hook can never break the audit path
                pass
    return record


class Span:
    """Times one unit of work with perf_counter_ns (valid inside this span only)."""

    def __init__(self, parent_span_id: Optional[str] = None) -> None:
        self.span_id = new_id()
        self.parent_span_id = parent_span_id
        self.start_ns = time.perf_counter_ns()

    def timing(self) -> dict[str, Any]:
        return {
            "span_id": self.span_id,
            "parent_span_id": self.parent_span_id,
            "start_ns": self.start_ns,
            "end_ns": time.perf_counter_ns(),
        }


# ----------------------------------------------------------------------- reader


def read_events(path: Path | str) -> Iterator[dict[str, Any]]:
    """Yield complete events. An unterminated last line is skipped because the
    writer may be mid-write."""
    p = Path(path)
    if not p.exists():
        return
    with p.open("r", encoding="utf-8") as fh:
        for line in fh:
            if not line.endswith("\n"):
                break
            line = line.strip()
            if line:
                yield json.loads(line)


def trace_for(
    events: Iterator[dict[str, Any]] | list[dict[str, Any]],
    *,
    transaction_id: Optional[str] = None,
    trace_id: Optional[str] = None,
) -> list[dict[str, Any]]:
    """UI trace: a pure read over recorded events. Never calls a model."""
    selected = [
        e
        for e in events
        if (transaction_id and e.get("transaction_id") == transaction_id)
        or (trace_id and e.get("trace_id") == trace_id)
    ]
    return sorted(selected, key=lambda e: (e["recorded_at_ns"], e["pid"], e["seq"]))


class RunCounter:
    """Counts emitted events per component, for the closing run.summary."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self.counts: dict[str, int] = {}

    def add(self, event_type: str) -> None:
        with self._lock:
            self.counts[event_type] = self.counts.get(event_type, 0) + 1

    def summary(self, *, run_id: str, component: str) -> dict[str, Any]:
        return emit(
            event_type="run.summary",
            run_id=run_id,
            component=component,
            decision="SUMMARY",
            reason_code="SUMMARY",
            data={"counts": dict(self.counts)},
        )


VALID_EVENT_TYPES = frozenset(get_args(EventType))
EventFn = Callable[..., dict[str, Any]]
