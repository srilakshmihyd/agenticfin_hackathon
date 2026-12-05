"""LangGraph checkpoint backends.

RISK_CHECKPOINT_BACKEND=memory   default; works only inside one process
RISK_CHECKPOINT_BACKEND=mongodb  MongoDBSaver with collections
                            langgraph_checkpoints and langgraph_checkpoint_writes
RISK_CHECKPOINT_TTL_SECONDS      TTL for mongodb checkpoints (default 604800, minimum 60).
                            Checkpoints hold raw model context, so they expire.

Missing configuration or package raises a ServiceError. There is never a silent
switch to memory. Checkpoint contents are never copied into audit events or traces.
"""

from __future__ import annotations

import os
from typing import Any, Optional

from agentcircuit.shared.errors import ServiceError

DEFAULT_TTL_SECONDS = 604_800
MIN_TTL_SECONDS = 60
CHECKPOINT_COLLECTION = "langgraph_checkpoints"
WRITES_COLLECTION = "langgraph_checkpoint_writes"


def ttl_from_env() -> int:
    raw = os.environ.get("RISK_CHECKPOINT_TTL_SECONDS", "").strip()
    if not raw:
        return DEFAULT_TTL_SECONDS
    try:
        ttl = int(raw)
    except ValueError as exc:
        raise ServiceError("CHECKPOINTER_UNAVAILABLE", "RISK_CHECKPOINT_TTL_SECONDS must be an integer") from exc
    if ttl < MIN_TTL_SECONDS:
        raise ServiceError("CHECKPOINTER_UNAVAILABLE", f"RISK_CHECKPOINT_TTL_SECONDS must be >= {MIN_TTL_SECONDS}")
    return ttl


def create_checkpointer(backend: Optional[str] = None, *, mongo_client: Any = None, database: str = "") -> Any:
    backend = (backend or os.environ.get("RISK_CHECKPOINT_BACKEND", "memory")).strip().lower()
    if backend == "memory":
        from langgraph.checkpoint.memory import InMemorySaver

        return InMemorySaver()
    if backend != "mongodb":
        raise ServiceError("CHECKPOINTER_UNAVAILABLE", f"unknown RISK_CHECKPOINT_BACKEND {backend!r}")
    if mongo_client is None:
        raise ServiceError("MONGODB_NOT_CONFIGURED", "mongodb checkpoints need a configured client")
    if not database:
        raise ServiceError("MONGODB_NOT_CONFIGURED", "mongodb checkpoints need RISK_MONGODB_DATABASE")
    try:
        from langgraph.checkpoint.mongodb import MongoDBSaver
    except ImportError as exc:
        raise ServiceError("CHECKPOINTER_UNAVAILABLE", "install the 'persistence' extra") from exc
    from pymongo.errors import PyMongoError

    try:
        return MongoDBSaver(
            mongo_client,
            db_name=database,
            checkpoint_collection_name=CHECKPOINT_COLLECTION,
            writes_collection_name=WRITES_COLLECTION,
            ttl=ttl_from_env(),
        )
    except PyMongoError as exc:
        # e.g. IndexOptionsConflict when an existing TTL index has a different lifetime.
        raise ServiceError("CHECKPOINTER_UNAVAILABLE", type(exc).__name__) from exc
