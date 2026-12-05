"""Shared memory: every state change is written to Cognee, and investigators can search it.

- Capture: ``emit()`` calls the hook registered here after each audit event. Only events that
  change something are kept (see CHANGE_EVENTS). Events are queued and written by one
  background thread, so a slow or failing Cognee never blocks or breaks the payment path.
- Scope: one Cognee dataset per run (``run_<run_id>``). Search never crosses runs.
- Trust: memory is derived text, so recalled results are UNVERIFIED advisory evidence. They
  never count toward enforcement (reports.decide_enforcement only counts VERIFIED INTERNAL).
- Config: RISK_OPENAI_KEY + RISK_OPENAI_LLM_MODEL for graph building; local fastembed embeddings.
  Off unless RISK_COGNEE_ENABLED=true and a key is set. Redacted audit text only, never raw prompts.
"""

from __future__ import annotations

import asyncio
import os
import queue
import re
import threading
from typing import Any, Optional

CHANGE_EVENTS = frozenset({
    "risk.decision", "risk.resolution", "ledger.transfer", "hold.enqueued",
    "investigation.report", "enforcement.decision", "review.decision",
    "account.restricted", "account.recovered",
})
BATCH_MAX = 20
BATCH_WAIT_S = 3.0
QUEUE_MAX = 5000


def dataset_for(run_id: str) -> str:
    return "run_" + re.sub(r"[^A-Za-z0-9_]", "_", run_id)[:80]


def event_to_text(e: dict[str, Any]) -> str:
    """One short, factual sentence per change. Built from already-redacted audit fields."""
    parts = [f"Run {e.get('run_id')} change {e.get('event_type')} -> {e.get('decision')}"
             f" ({e.get('reason_code')})"]
    if e.get("rule_id"):
        parts.append(f"rule {e['rule_id']}")
    if e.get("transaction_id"):
        parts.append(f"payment {e['transaction_id']}")
    if e.get("sender_id") or e.get("receiver_id"):
        parts.append(f"from {e.get('sender_id')} to {e.get('receiver_id')}")
    if e.get("amount_cents") is not None:
        parts.append(f"amount {e['amount_cents']} cents")
    if e.get("investigation_id"):
        parts.append(f"investigation {e['investigation_id']}")
    if e.get("agent_ids"):
        parts.append("agents " + ", ".join(map(str, e["agent_ids"][:8])))
    if e.get("reason"):
        parts.append("reason: " + str(e["reason"])[:280])
    data = e.get("data") or {}
    for key in ("recommendation", "verified_patterns", "stop_reason"):
        if data.get(key):
            parts.append(f"{key}: {data[key]}")
    return "; ".join(parts) + f". [seq {e.get('seq')}, at_ns {e.get('recorded_at_ns')}]"


class _CogneeBackend:
    """Thin wrapper so tests can swap in a fake."""

    def __init__(self) -> None:
        os.environ.setdefault("ENABLE_BACKEND_ACCESS_CONTROL", "false")
        import cognee

        self.cognee = cognee
        key = os.environ.get("RISK_OPENAI_KEY") or ""
        cognee.config.set_llm_config({
            "llm_provider": "openai", "llm_model": os.environ.get("RISK_OPENAI_LLM_MODEL", "gpt-4o-mini"),
            "llm_api_key": key,
        })
        cognee.config.set_embedding_config({
            "embedding_provider": os.environ.get("RISK_EMBEDDING_PROVIDER", "fastembed"),
            "embedding_model": os.environ.get("RISK_EMBEDDING_MODEL", "BAAI/bge-small-en-v1.5"),
            "embedding_dimensions": int(os.environ.get("RISK_EMBEDDING_DIMENSIONS", "384")),
        })
        root = os.environ.get("RISK_COGNEE_SYSTEM_ROOT")
        if root:
            cognee.config.system_root_directory(root)
            cognee.config.data_root_directory(root + "/data")

    async def write(self, dataset: str, texts: list[str]) -> None:
        await self.cognee.add(texts, dataset_name=dataset)
        await self.cognee.cognify(datasets=[dataset])

    async def search(self, dataset: str, query: str, top_k: int) -> list[str]:
        res = await self.cognee.search(query, datasets=[dataset], top_k=top_k)
        return [str(r)[:1000] for r in res][:top_k]

    async def view(self, run_id: str, limit: int) -> dict[str, Any]:
        """Read-only dump of this run's part of the graph. Cognee keeps one graph for all
        datasets here, so chunks are matched to the run by the text we wrote ("Run <id> ...")
        and the graph is expanded from those chunks only."""
        from cognee.infrastructure.databases.graph import get_graph_engine

        engine = await get_graph_engine()
        nodes, edges = await engine.get_graph_data()
        props = {str(nid): p for nid, p in nodes}
        marker = f"Run {run_id} "
        chunks = {nid for nid, p in props.items()
                  if p.get("type") == "DocumentChunk" and marker in str(p.get("text", ""))}
        keep = set(chunks)
        for src, dst, rel, _ in edges:  # entities/summaries linked to this run's chunks
            src, dst = str(src), str(dst)
            if src in chunks:
                keep.add(dst)
            if dst in chunks and props.get(src, {}).get("type") in ("TextSummary",):
                keep.add(src)
        out_nodes = [{"id": nid, "type": p.get("type"), "name": p.get("name") or "",
                      "text": str(p.get("text", ""))[:600]} for nid, p in props.items() if nid in keep]
        order = {"DocumentChunk": 0, "TextSummary": 1, "Entity": 2}
        out_nodes.sort(key=lambda n: (order.get(n["type"], 9), n["name"]))
        out_edges = [{"from": props.get(str(s), {}).get("name") or str(s)[:8],
                      "relation": str(rel),
                      "to": props.get(str(d), {}).get("name") or str(d)[:8]}
                     for s, d, rel, _ in edges
                     if str(s) in keep and str(d) in keep and props.get(str(s), {}).get("type") == "Entity"]
        return {"nodes": out_nodes[:limit], "node_count": len(out_nodes),
                "edges": out_edges[:limit], "edge_count": len(out_edges),
                "chunks": len(chunks)}


class SharedMemory:
    def __init__(self, backend: Any) -> None:
        self.backend = backend
        self._q: "queue.Queue[Optional[dict[str, Any]]]" = queue.Queue(QUEUE_MAX)
        self.written = 0
        self.dropped = 0
        self.failed = 0
        self.last_error = ""
        self._thread = threading.Thread(target=self._worker, name="cognee-memory", daemon=True)
        self._thread.start()

    # ---- capture (called from emit; must never raise or block)
    def hook(self, event: dict[str, Any]) -> None:
        if event.get("event_type") not in CHANGE_EVENTS:
            return
        try:
            self._q.put_nowait(event)
        except queue.Full:
            self.dropped += 1

    def _worker(self) -> None:
        loop = asyncio.new_event_loop()
        while True:
            first = self._q.get()
            if first is None:
                return
            batch = [first]
            try:
                while len(batch) < BATCH_MAX:
                    nxt = self._q.get(timeout=BATCH_WAIT_S)
                    if nxt is None:
                        break
                    batch.append(nxt)
            except queue.Empty:
                pass
            by_run: dict[str, list[str]] = {}
            for e in batch:
                by_run.setdefault(dataset_for(str(e.get("run_id"))), []).append(event_to_text(e))
            for ds, texts in by_run.items():
                try:
                    loop.run_until_complete(self.backend.write(ds, texts))
                    self.written += len(texts)
                except Exception as exc:  # memory is best effort: record and carry on
                    self.failed += len(texts)
                    self.last_error = type(exc).__name__
            for _ in batch:
                self._q.task_done()

    def flush(self, timeout: float = 60.0) -> bool:
        """Wait until queued changes are written (tests, shutdown)."""
        done = threading.Event()
        threading.Thread(target=lambda: (self._q.join(), done.set()), daemon=True).start()
        return done.wait(timeout)

    # ---- recall
    def search(self, run_id: str, query: str, top_k: int = 5) -> list[str]:
        loop = asyncio.new_event_loop()
        try:
            return loop.run_until_complete(self.backend.search(dataset_for(run_id), query, top_k))
        finally:
            loop.close()

    def view(self, run_id: str, limit: int = 200) -> dict[str, Any]:
        loop = asyncio.new_event_loop()
        try:
            return loop.run_until_complete(self.backend.view(run_id, limit))
        finally:
            loop.close()

    def status(self) -> dict[str, Any]:
        return {"enabled": True, "queued": self._q.qsize(), "written": self.written,
                "failed": self.failed, "dropped": self.dropped, "last_error": self.last_error}


_memory: Optional[SharedMemory] = None
_init_lock = threading.Lock()


def enabled() -> bool:
    return os.environ.get("RISK_COGNEE_ENABLED", "").lower() == "true" and bool(os.environ.get("RISK_OPENAI_KEY"))


def get_memory() -> Optional[SharedMemory]:
    """The process-wide memory, created on first use; None when disabled."""
    global _memory
    with _init_lock:
        if _memory is None and enabled():
            _memory = SharedMemory(_CogneeBackend())
            from agentcircuit.shared.observability import add_event_hook

            add_event_hook(_memory.hook)
        return _memory


def install(memory: Optional[SharedMemory]) -> None:
    """Tests: install (or clear) a memory with a fake backend."""
    global _memory
    from agentcircuit.shared.observability import add_event_hook, remove_event_hook

    with _init_lock:
        if _memory is not None:
            remove_event_hook(_memory.hook)
        _memory = memory
        if memory is not None:
            add_event_hook(memory.hook)


def status() -> dict[str, Any]:
    m = _memory
    if m is not None:
        return m.status()
    why = ("RISK_COGNEE_ENABLED is not true" if os.environ.get("RISK_COGNEE_ENABLED", "").lower() != "true"
           else "RISK_OPENAI_KEY is not set")
    return {"enabled": False, "reason": why}
