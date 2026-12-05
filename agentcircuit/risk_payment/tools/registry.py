"""Read-only investigator tools.

- Configuration (names, enabled, live/batch, schema, bounds) comes only from
  tools.toml.
- Implementations are registered in FUNCTIONS. A tool named in tools.toml with
  no FUNCTIONS entry is unavailable. Nothing is ever loaded by import path.
- Arguments are validated against a strict schema built from tools.toml.
- Tools read through ``repository.read(run_id)``. They cannot write. Evidence
  they produce is returned as drafts, and the investigator persists it.
"""

from __future__ import annotations

import hashlib
import json
import tomllib
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any, Callable, Optional

from pydantic import ConfigDict, Field, ValidationError, create_model

from agentcircuit.contracts import Decision, EvidenceSource, EvidenceStatus, PaymentRequest, iso
from agentcircuit.risk_payment.assessment import assess
from agentcircuit.risk_payment.detectors import DetectorConfig
from agentcircuit.risk_payment.policy import POLICY_CATALOG
from agentcircuit.risk_payment.scoring import ScoringConfig

TOOLS_TOML = Path(__file__).with_name("tools.toml")
MAX_RESULT_BYTES = 32_000


class ToolError(RuntimeError):
    pass


@dataclass
class ToolContext:
    repository: Any
    run_id: str
    investigation_id: str
    payment_id: str
    now: datetime
    detector_cfg: DetectorConfig = field(default_factory=DetectorConfig)
    scoring_cfg: ScoringConfig = field(default_factory=ScoringConfig)


@dataclass(frozen=True)
class ToolSpec:
    name: str
    enabled: bool
    mode: str
    description: str
    params: dict[str, dict[str, Any]]
    max_results: Optional[int]

    def openai_schema(self) -> dict[str, Any]:
        props: dict[str, Any] = {}
        required = []
        for pname, p in self.params.items():
            js: dict[str, Any] = {"type": p["type"]}
            if "min" in p:
                js["minimum"] = p["min"]
            if "max" in p:
                js["maximum"] = p["max"]
            props[pname] = js
            if p.get("required"):
                required.append(pname)
        return {
            "type": "function",
            "function": {
                "name": self.name,
                "description": self.description,
                "parameters": {
                    "type": "object",
                    "properties": props,
                    "required": required,
                    "additionalProperties": False,
                },
            },
        }

    def args_model(self):
        fields: dict[str, Any] = {}
        for pname, p in self.params.items():
            if p["type"] == "string":
                typ: Any = str
                kw: dict[str, Any] = {"min_length": 1, "max_length": 128, "strict": True}
            elif p["type"] == "integer":
                typ = int
                kw = {"ge": p.get("min"), "le": p.get("max"), "strict": True}
            else:
                raise ToolError(f"unsupported param type {p['type']!r} in {self.name}")
            if p.get("required"):
                fields[pname] = (typ, Field(**kw))
            else:
                fields[pname] = (Optional[typ], Field(default=None, **kw))
        return create_model(f"{self.name}_args", __config__=ConfigDict(extra="forbid"), **fields)


# --------------------------------------------------------------- evidence drafts


def _evidence_id(ctx: ToolContext, tool: str, args: dict[str, Any], index: int) -> str:
    """Deterministic, so a replayed call issues the same IDs (no duplicates)."""
    digest = hashlib.sha256(json.dumps(args, sort_keys=True).encode()).hexdigest()[:12]
    return f"ev-{ctx.investigation_id}-{tool}-{digest}-{index}"


def _draft(
    ctx: ToolContext,
    tool: str,
    args: dict[str, Any],
    index: int,
    *,
    source: EvidenceSource,
    summary: str,
    data: dict[str, Any],
    pattern: Optional[str] = None,
) -> dict[str, Any]:
    status = EvidenceStatus.VERIFIED if source is EvidenceSource.INTERNAL else EvidenceStatus.UNVERIFIED
    return {
        "run_id": ctx.run_id,
        "evidence_id": _evidence_id(ctx, tool, args, index),
        "investigation_id": ctx.investigation_id,
        "source": source.value,
        "status": status.value,
        "tool": tool,
        "summary": summary,
        "data": data,
        "pattern": pattern,
        "issued_at": iso(ctx.now),
    }


def _held_request(uow: Any, ctx: ToolContext, payment_id: str) -> tuple[dict[str, Any], PaymentRequest]:
    # Scope: an investigation can only look at its own payment.
    if payment_id != ctx.payment_id:
        raise ToolError("payment is outside this investigation's scope")
    payment = uow.get("payment_requests", payment_id)
    if payment is None:
        raise ToolError("payment not found in this run")
    return payment, PaymentRequest.model_validate(payment["request"])


# ------------------------------------------------------------- implementations


def get_payment(ctx: ToolContext, *, payment_id: str) -> dict[str, Any]:
    with ctx.repository.read(ctx.run_id) as uow:
        payment, request = _held_request(uow, ctx, payment_id)
        decision = uow.get("decisions", payment_id)
    data = {
        "payment_id": payment_id,
        "sender_account_id": request.sender_account_id,
        "receiver_account_id": request.receiver_account_id,
        "amount_cents": request.amount_cents,
        "currency": request.currency,
        "requested_at": iso(request.requested_at),
        "status": payment["status"],
        "decision": decision and decision["decision"],
    }
    ev = _draft(ctx, "get_payment", {"payment_id": payment_id}, 0, source=EvidenceSource.INTERNAL,
                summary="held payment record", data=data)
    return {"result": data, "evidence": [ev]}


def get_account_activity(ctx: ToolContext, *, account_id: str, limit: Optional[int] = None) -> dict[str, Any]:
    limit = limit or 20
    with ctx.repository.read(ctx.run_id) as uow:
        if uow.get("accounts", account_id) is None:
            raise ToolError("account not found in this run")
        rows = uow.find(
            "transactions",
            lambda d: d["sender_id"] == account_id or d["receiver_id"] == account_id,
        )
    rows.sort(key=lambda d: (d["timestamp"], d["transaction_id"]), reverse=True)
    rows = rows[:limit]
    data = {
        "account_id": account_id,
        "transfers": [
            {k: r[k] for k in ("transaction_id", "sender_id", "receiver_id", "amount_cents", "timestamp")}
            for r in rows
        ],
    }
    args = {"account_id": account_id, "limit": limit}
    ev = _draft(ctx, "get_account_activity", args, 0, source=EvidenceSource.INTERNAL,
                summary=f"{len(rows)} settled transfers for {account_id}", data=data)
    return {"result": data, "evidence": [ev]}


def run_detectors_tool(ctx: ToolContext, *, payment_id: str) -> dict[str, Any]:
    with ctx.repository.read(ctx.run_id) as uow:
        payment, request = _held_request(uow, ctx, payment_id)
        decision = uow.get("decisions", payment_id)
        # Assess as of the hold time so the result is reproducible.
        at = datetime.fromisoformat(decision["decided_at"]) if decision else request.requested_at
        outcome, assessment = assess(uow, request, payment_id=payment_id, at=at,
                                     detector_cfg=ctx.detector_cfg, scoring_cfg=ctx.scoring_cfg)
    evidence = []
    for i, sig in enumerate(outcome.signals):
        evidence.append(
            _draft(ctx, "run_detectors", {"payment_id": payment_id}, i, source=EvidenceSource.INTERNAL,
                   summary=sig.detail, pattern=sig.detector,
                   data={"reason_code": sig.reason_code, "score": sig.score, "agent_ids": list(sig.agent_ids),
                         "transfer_ids": list(sig.transfer_ids), "assessed_at": iso(at)})
        )
    result = {
        "score": assessment.score,
        "complete": assessment.complete,
        "incomplete_reasons": list(assessment.incomplete_reasons),
        "patterns": [s.detector for s in outcome.signals],
    }
    return {"result": result, "evidence": evidence}


def get_account(ctx: ToolContext, *, account_id: str) -> dict[str, Any]:
    with ctx.repository.read(ctx.run_id) as uow:
        doc = uow.get("accounts", account_id)
    if doc is None:
        raise ToolError("account not found in this run")
    data = {k: doc.get(k) for k in ("account_id", "agent_id", "currency", "balance_cents", "account_status",
                                    "per_payment_limit_cents", "daily_limit_cents", "restriction_id")}
    ev = _draft(ctx, "get_account", {"account_id": account_id}, 0, source=EvidenceSource.INTERNAL,
                summary=f"account record for {account_id}", data=data)
    return {"result": data, "evidence": [ev]}


def list_recent_payments(ctx: ToolContext, *, limit: Optional[int] = None) -> dict[str, Any]:
    limit = limit or 20
    with ctx.repository.read(ctx.run_id) as uow:
        rows = uow.find("payment_requests")
    items = []
    for r in rows:
        req = r.get("request", {})
        items.append({"payment_id": r.get("payment_id"), "status": r.get("status"),
                      "sender": req.get("sender_account_id"), "receiver": req.get("receiver_account_id"),
                      "amount_cents": req.get("amount_cents"), "requested_at": req.get("requested_at")})
    items.sort(key=lambda d: (d["requested_at"] or "", d["payment_id"] or ""), reverse=True)
    data = {"payments": items[:limit], "total": len(items)}
    ev = _draft(ctx, "list_recent_payments", {"limit": limit}, 0, source=EvidenceSource.INTERNAL,
                summary=f"{len(items[:limit])} of {len(items)} payments in this run", data=data)
    return {"result": data, "evidence": [ev]}


def get_run_overview(ctx: ToolContext) -> dict[str, Any]:
    with ctx.repository.read(ctx.run_id) as uow:
        payments = uow.find("payment_requests")
        accounts = uow.find("accounts")
        flagged = uow.find("flagged_relationships")
        restrictions = uow.find("restrictions")
        transfers, truncated = uow.find_transactions(limit=1000)
    by_status: dict[str, int] = {}
    for p in payments:
        by_status[p.get("status", "?")] = by_status.get(p.get("status", "?"), 0) + 1
    volume: dict[str, int] = {}
    for t in transfers:
        for acct in (t["sender_id"], t["receiver_id"]):
            volume[acct] = volume.get(acct, 0) + t["amount_cents"]
    busiest = sorted(volume.items(), key=lambda kv: (-kv[1], kv[0]))[:5]
    data = {"payments_by_status": by_status, "accounts": len(accounts), "settled_transfers": len(transfers),
            "transfers_truncated": truncated, "flagged_relationships": len(flagged),
            "restrictions": len(restrictions),
            "busiest_accounts": [{"account_id": a, "volume_cents": v} for a, v in busiest]}
    ev = _draft(ctx, "get_run_overview", {}, 0, source=EvidenceSource.INTERNAL,
                summary="run-wide counts and busiest accounts", data=data)
    return {"result": data, "evidence": [ev]}


def _iso_or_error(value: Optional[str], name: str) -> Optional[str]:
    if value is None:
        return None
    try:
        return iso(datetime.fromisoformat(value.replace("Z", "+00:00")))
    except ValueError as exc:
        raise ToolError(f"{name} must be an ISO-8601 UTC timestamp") from exc


def search_transactions(ctx: ToolContext, *, sender_id: Optional[str] = None, receiver_id: Optional[str] = None,
                        account_id: Optional[str] = None, min_amount_cents: Optional[int] = None,
                        max_amount_cents: Optional[int] = None, since: Optional[str] = None,
                        until: Optional[str] = None, limit: Optional[int] = None) -> dict[str, Any]:
    """Typed filters over this run's settled transfers. No free-form query, bounded, read-only."""
    limit = limit or 20
    if not any(v is not None for v in (sender_id, receiver_id, account_id, min_amount_cents, max_amount_cents,
                                       since, until)):
        raise ToolError("give at least one filter")
    if min_amount_cents is not None and max_amount_cents is not None and min_amount_cents > max_amount_cents:
        raise ToolError("min_amount_cents is greater than max_amount_cents")
    since_i, until_i = _iso_or_error(since, "since"), _iso_or_error(until, "until")
    with ctx.repository.read(ctx.run_id) as uow:
        rows, truncated = uow.find_transactions(account_id=account_id, sender_id=sender_id, receiver_id=receiver_id,
                                                since=since_i, until=until_i, limit=1000)
    rows = [r for r in rows
            if (min_amount_cents is None or r["amount_cents"] >= min_amount_cents)
            and (max_amount_cents is None or r["amount_cents"] <= max_amount_cents)]
    shown = rows[:limit]
    data = {"count_matched": len(rows), "shown": len(shown), "scan_truncated": truncated,
            "transfers": [{k: r[k] for k in ("transaction_id", "sender_id", "receiver_id", "amount_cents", "timestamp")}
                          for r in shown]}
    args = {"sender_id": sender_id, "receiver_id": receiver_id, "account_id": account_id,
            "min": min_amount_cents, "max": max_amount_cents, "since": since_i, "until": until_i, "limit": limit}
    ev = _draft(ctx, "search_transactions", args, 0, source=EvidenceSource.INTERNAL,
                summary=f"{len(rows)} settled transfer(s) matched, {len(shown)} shown", data=data)
    return {"result": data, "evidence": [ev]}


def search_events(ctx: ToolContext, *, event_type: Optional[str] = None, account_id: Optional[str] = None,
                  transaction_id: Optional[str] = None, limit: Optional[int] = None) -> dict[str, Any]:
    """Audit-event search for this run. Returns only whitelisted fields; never simulator labels or memos."""
    limit = limit or 20
    if event_type is None and account_id is None and transaction_id is None:
        raise ToolError("give at least one filter")
    finder = getattr(ctx.repository, "find_events", None)
    if finder is None:
        raise ToolError("this repository has no event log")
    events = finder(ctx.run_id, event_type=event_type, account_id=account_id,
                    transaction_id=transaction_id, limit=limit)
    data = {"events": events, "shown": len(events)}
    ev = _draft(ctx, "search_events", {"event_type": event_type, "account_id": account_id,
                                       "transaction_id": transaction_id, "limit": limit}, 0,
                source=EvidenceSource.INTERNAL, summary=f"{len(events)} audit event(s) found", data=data)
    return {"result": data, "evidence": [ev]}


def get_policy(ctx: ToolContext, *, policy_id: str) -> dict[str, Any]:
    if policy_id not in POLICY_CATALOG:
        raise ToolError("unknown policy")
    return {"result": {"policy_id": policy_id, "text": POLICY_CATALOG[policy_id]}, "evidence": []}


def _account_features(ctx: ToolContext, account_id: str) -> tuple[dict[str, list[dict[str, Any]]], list[str]]:
    with ctx.repository.read(ctx.run_id) as uow:
        if uow.get("accounts", account_id) is None:
            raise ToolError("account not found in this run")
        transfers = uow.find("transactions")
        accounts = [a["account_id"] for a in uow.find("accounts")]
    edges = [
        {"src": t["sender_id"], "dst": t["receiver_id"], "amount_cents": t["amount_cents"],
         "ts": datetime.fromisoformat(t["timestamp"]).timestamp()}
        for t in transfers
    ]
    return {"edges": edges}, accounts


def ml_fraud_score(ctx: ToolContext, *, account_id: str) -> dict[str, Any]:
    try:
        from agentcircuit_ml import advisory
    except ImportError as exc:
        raise ToolError("agentcircuit-ml package is not installed") from exc
    graph, accounts = _account_features(ctx, account_id)
    scores = advisory.fraud_scores(graph["edges"], accounts, account_id)
    ev = _draft(ctx, "ml_fraud_score", {"account_id": account_id}, 0, source=EvidenceSource.ML,
                summary="advisory ML fraud scores (synthetic-trained, UNVERIFIED)", data=scores)
    return {"result": scores, "evidence": [ev]}


def ml_similar_accounts(ctx: ToolContext, *, account_id: str, k: Optional[int] = None) -> dict[str, Any]:
    try:
        from agentcircuit_ml import advisory
    except ImportError as exc:
        raise ToolError("agentcircuit-ml package is not installed") from exc
    graph, accounts = _account_features(ctx, account_id)
    result = advisory.similar_accounts(graph["edges"], accounts, account_id, k=k or 5)
    ev = _draft(ctx, "ml_similar_accounts", {"account_id": account_id, "k": k or 5}, 0, source=EvidenceSource.ML,
                summary="advisory GNN similarity (exact cosine, UNVERIFIED)", data=result)
    return {"result": result, "evidence": [ev]}


def memory_search(ctx: ToolContext, *, query: str) -> dict[str, Any]:
    from agentcircuit.shared import memory

    mem = memory.get_memory()
    if mem is None:
        raise ToolError("shared memory is not enabled: " + str(memory.status().get("reason")))
    try:
        hits = mem.search(ctx.run_id, query, top_k=5)  # this run's dataset only
    except Exception as exc:
        raise ToolError("shared memory search failed: " + type(exc).__name__) from exc
    data = {"query": query, "results": hits}
    ev = _draft(ctx, "memory_search", {"query": query}, 0, source=EvidenceSource.MEMORY,
                summary=f"{len(hits)} shared-memory result(s) (UNVERIFIED, derived text)", data=data)
    return {"result": data, "evidence": [ev]}


def public_name_lookup(ctx: ToolContext, *, name: str) -> dict[str, Any]:
    from agentcircuit.integrations import nimble

    result = nimble.lookup_public_name(name)
    ev = _draft(ctx, "public_name_lookup", {"name": name}, 0, source=EvidenceSource.EXTERNAL,
                summary="public-name lookup (UNVERIFIED)", data=result)
    return {"result": result, "evidence": [ev]}


FUNCTIONS: dict[str, Callable[..., dict[str, Any]]] = {
    "get_payment": get_payment,
    "get_account_activity": get_account_activity,
    "run_detectors": run_detectors_tool,
    "get_policy": get_policy,
    "get_account": get_account,
    "list_recent_payments": list_recent_payments,
    "get_run_overview": get_run_overview,
    "search_transactions": search_transactions,
    "search_events": search_events,
    "ml_fraud_score": ml_fraud_score,
    "ml_similar_accounts": ml_similar_accounts,
    "public_name_lookup": public_name_lookup,
    "memory_search": memory_search,
}


# --------------------------------------------------------------------- registry


class ToolRegistry:
    def __init__(self, specs: dict[str, ToolSpec], functions: dict[str, Callable[..., dict[str, Any]]]):
        self.specs = specs
        self.functions = functions
        self._arg_models = {name: spec.args_model() for name, spec in specs.items()}

    @classmethod
    def load(cls, path: Path = TOOLS_TOML, functions: Optional[dict[str, Callable[..., Any]]] = None) -> "ToolRegistry":
        raw = tomllib.loads(path.read_text(encoding="utf-8"))
        specs = {}
        for name, cfg in raw.get("tools", {}).items():
            mode = cfg.get("mode", "live")
            if mode not in ("live", "batch", "analysis"):
                raise ToolError(f"tool {name}: mode must be 'live', 'batch' or 'analysis'")
            specs[name] = ToolSpec(
                name=name,
                enabled=bool(cfg.get("enabled", False)),
                mode=mode,
                description=str(cfg.get("description", "")),
                params=dict(cfg.get("params", {})),
                max_results=cfg.get("max_results"),
            )
        return cls(specs, FUNCTIONS if functions is None else functions)

    def available(self, mode: str) -> list[ToolSpec]:
        # analysis: admin-started investigations of any target; adds the run-wide tools.
        # Held-payment investigations (live/batch) never see the analysis-only tools.
        modes = {"live": {"live"}, "analysis": {"live", "analysis"}}.get(mode, {"live", "batch"})
        return [
            s for s in self.specs.values() if s.enabled and s.mode in modes and s.name in self.functions
        ]

    def schemas(self, mode: str) -> list[dict[str, Any]]:
        return [s.openai_schema() for s in self.available(mode)]

    def call(self, ctx: ToolContext, name: str, arguments: Any, *, mode: str) -> dict[str, Any]:
        allowed = {s.name for s in self.available(mode)}
        if name not in allowed:
            raise ToolError(f"tool {name!r} is not available in {mode} mode")
        if not isinstance(arguments, dict):
            raise ToolError("tool arguments must be an object")
        try:
            args = self._arg_models[name].model_validate(arguments).model_dump(exclude_none=True)
        except ValidationError as exc:
            raise ToolError(f"invalid arguments for {name}: {exc.error_count()} error(s)") from exc
        out = self.functions[name](ctx, **args)
        if len(json.dumps(out, default=str)) > MAX_RESULT_BYTES:
            raise ToolError(f"{name} result exceeds {MAX_RESULT_BYTES} bytes")
        for ev in out.get("evidence", []):
            if ev["run_id"] != ctx.run_id or ev["investigation_id"] != ctx.investigation_id:
                raise ToolError("tool produced evidence outside its scope")
        return out
