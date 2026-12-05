"""Event schema and the single write path for the run log.

Everything the dashboard, the metrics and the invariant checks know comes
from this file's output: one JSON object per line, appended, never edited.
One file is one run.

Invariants this module keeps:
- emit() is the only writer. span() is sugar that calls emit() once, on exit.
- A span is ONE line carrying both timestamps, so no start/end pairing exists
  to get wrong. Children can therefore appear in the file before their parent.
- seq increases by exactly 1 per emit() per process, under a lock. A gap in
  the file means a lost event; invariants.py checks for that.
- emit() never raises into a teammate's pipeline unless strict mode is on. A
  malformed event is written as an `obs_error` line, which fails an invariant
  and turns the dashboard red, so mistakes are loud but not fatal mid-demo.
- Timestamps are time.perf_counter_ns(): monotonic and only comparable inside
  one process. Nothing here looks at the wall clock.
"""

from __future__ import annotations

import contextvars
import logging
import os
import threading
import time
import uuid
from contextlib import contextmanager
from types import SimpleNamespace
from typing import Any, Iterator, Literal

from pydantic import BaseModel, ConfigDict, model_validator

log = logging.getLogger("obs")

Component = Literal["simulator", "risk", "graph", "dispute", "qwen", "gemini", "llm", "investigator", "obs"]
Kind = Literal[
    "run_start", "run_end", "tx_sent", "tx_received", "check", "cycle_detected",
    "freeze", "unfreeze", "tx_decision", "llm_call", "validation", "dispute_filed", "dispute_decision", "step",
    "obs_error",
]
# Metrics key on these exact strings, so these four kinds have a closed vocabulary.
# The dispute words are the team's own (agentcircuit.shared.observability.DecisionValue).
DECISIONS = {
    "tx_decision": {"approve", "reject", "hold"},
    "check": {"pass", "fail"},
    "validation": {"valid", "invalid"},
    "dispute_decision": {"approve_dispute", "refund_payment", "unfreeze_account", "reject_dispute", "keep_frozen",
                         "human_review"},
}
REQUIRED = {
    "tx_sent": ("tx_id", "src", "dst", "amount"),
    "tx_received": ("tx_id",),
    "tx_decision": ("tx_id",),
    "check": ("rule",),
    "cycle_detected": ("agents",),
    "freeze": ("agents",),
    "unfreeze": ("agents",),
    "llm_call": ("request",),
    "dispute_filed": ("dispute_id",),
}


class Event(BaseModel):
    model_config = ConfigDict(extra="forbid")

    seq: int
    pid: int
    trace_id: str
    span_id: str
    parent_id: str | None = None
    component: Component
    kind: Kind
    t_start_ns: int
    t_end_ns: int
    tx_id: str | None = None
    dispute_id: str | None = None
    src: str | None = None
    dst: str | None = None
    agents: list[str] = []
    amount: float | None = None
    decision: str | None = None
    rule: str | None = None
    reason: str | None = None
    attempt: int | None = None
    truth: bool | None = None
    ring_id: str | None = None
    request: Any = None
    response: Any = None
    attrs: dict[str, Any] = {}

    @model_validator(mode="after")
    def _kind_rules(self) -> Event:
        allowed = DECISIONS.get(self.kind)
        if allowed and self.decision not in allowed:
            raise ValueError(f"{self.kind}.decision must be one of {sorted(allowed)}, got {self.decision!r}")
        missing = [f for f in REQUIRED.get(self.kind, ()) if getattr(self, f) in (None, [])]
        if missing:
            raise ValueError(f"{self.kind} requires {missing}")
        if self.t_end_ns < self.t_start_ns:
            raise ValueError("t_end_ns < t_start_ns")
        return self


_lock = threading.Lock()
_ctx: contextvars.ContextVar[dict | None] = contextvars.ContextVar("obs_span", default=None)
_S = SimpleNamespace(fh=None, path=None, seq=0, fault=None, strict=False, clock=time.perf_counter_ns)


def configure(path: str | None = None, *, fault: str | None = None, strict: bool | None = None) -> str:
    """Start a new run log. Optional: the first emit() calls this with defaults."""
    with _lock:
        if _S.fh:
            _S.fh.close()
        _S.path = path or os.environ.get("OBS_LOG") or time.strftime("runs/%Y%m%d-%H%M%S.jsonl")
        os.makedirs(os.path.dirname(_S.path) or ".", exist_ok=True)
        _S.fh = open(_S.path, "a", encoding="utf-8")
        _S.seq = 0
        _S.strict = os.environ.get("OBS_STRICT") == "1" if strict is None else strict
        name = fault or os.environ.get("OBS_FAULT")
        if name:
            from obs.faults import FAULTS  # imported late: faults are never loaded in a normal run
            _S.fault = FAULTS[name]()
        else:
            _S.fault = None
    return _S.path


def _new_id() -> str:
    return uuid.uuid4().hex[:16]


def _resolve(f: dict) -> dict:
    """Fill ids from the enclosing span, so teammates rarely pass them by hand."""
    cur = _ctx.get() or {}
    if f.get("tx_id") is None:
        f["tx_id"] = cur.get("tx_id")
    if f.get("trace_id") is None:
        f["trace_id"] = cur.get("trace_id") or f["tx_id"] or _new_id()
    if f.get("parent_id") is None:
        f["parent_id"] = cur.get("span_id")
    if f.get("span_id") is None:
        f["span_id"] = _new_id()
    if f.get("t_start_ns") is None:
        f["t_start_ns"] = _S.clock()
    return f


def emit(component: str, kind: str, **fields: Any) -> Event | None:
    """Append one event. Returns it, or None if a fault dropped it."""
    f = _resolve({"component": component, "kind": kind, **fields})
    if f.get("t_end_ns") is None:
        f["t_end_ns"] = f["t_start_ns"]
    out = None
    for g in _S.fault(f) if _S.fault else (f,):
        out = _write(g)
    return out


@contextmanager
def span(component: str, kind: str, **fields: Any) -> Iterator[dict]:
    """Time a block. Yields the field dict: set decision/rule/reason/response on it."""
    f = _resolve({"component": component, "kind": kind, **fields})
    token = _ctx.set({"trace_id": f["trace_id"], "span_id": f["span_id"], "tx_id": f["tx_id"]})
    try:
        yield f
    except BaseException as exc:
        f["attrs"] = {**f.get("attrs", {}), "error": repr(exc)}
        raise
    finally:
        _ctx.reset(token)
        f["t_end_ns"] = _S.clock()
        emit(**f)


def _write(f: dict) -> Event | None:
    if _S.fh is None:
        configure()
    with _lock:
        seq = _S.seq
        _S.seq += 1
        if f.pop("_lose", False):  # fault injection only: seq consumed, line never written
            return None
        try:
            ev = Event(seq=seq, pid=os.getpid(), **f)
            line = ev.model_dump_json(exclude_defaults=True, fallback=repr)
        except Exception as exc:
            if _S.strict:
                _S.seq = seq
                raise
            log.error("obs: malformed event recorded as obs_error: %s", exc)
            now = _S.clock()
            ev = Event(
                seq=seq, pid=os.getpid(), trace_id=str(f.get("trace_id")), span_id=_new_id(),
                component="obs", kind="obs_error", t_start_ns=now, t_end_ns=now,
                reason=str(exc)[:500], attrs={"fields": repr(f)[:2000]},
            )
            line = ev.model_dump_json(exclude_defaults=True)
        _S.fh.write(line + "\n")
        _S.fh.flush()
        return ev


def parse_line(raw: bytes) -> Event:
    """A line that does not parse becomes an obs_error event, never an exception."""
    try:
        return Event.model_validate_json(raw)
    except ValueError as exc:
        return Event(
            seq=-1, pid=-1, trace_id="?", span_id=_new_id(), component="obs", kind="obs_error",
            t_start_ns=0, t_end_ns=0, reason=str(exc)[:500],
            attrs={"line": raw[:500].decode("utf-8", "replace")},
        )


class Tail:
    """Incremental reader. A finished file is just a tail that hits EOF on the first poll,
    which is why a recorded run and a live run go through the same code."""

    def __init__(self, path: str) -> None:
        self.path, self.pos = path, 0

    def poll(self) -> list[Event]:
        try:
            with open(self.path, "rb") as fh:
                fh.seek(self.pos)
                chunk = fh.read()
        except FileNotFoundError:
            return []
        end = chunk.rfind(b"\n") + 1  # a half-written last line waits for the next poll
        self.pos += end
        return [parse_line(line) for line in chunk[:end].split(b"\n") if line.strip()]


def read_events(path: str) -> list[Event]:
    return Tail(path).poll()
