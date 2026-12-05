"""Repository factory and MongoDB startup checks.

AGENTCIRCUIT_DB_BACKEND=memory   development and tests only (the default)
AGENTCIRCUIT_DB_BACKEND=mongodb  needs RISK_MONGODB_URI and RISK_MONGODB_DATABASE

Startup checks for mongodb:
- Connect with tz_aware=True, 15 s server selection timeout, 10 s connect timeout.
- Run `hello`. Neither setName nor msg=="isdbgrid" -> MONGODB_TRANSACTIONS_REQUIRED.
- Any PyMongoError at startup -> DATABASE_UNAVAILABLE.

The URI is a SecretStr. It is never logged, printed or included in an error.
A failure here never falls back to the in-memory backend.
"""

from __future__ import annotations

import os
from typing import Any, Optional

from pydantic import SecretStr

from agentcircuit.shared.errors import RepositoryError, ServiceError
from agentcircuit.shared.repository import InMemoryRepository, MongoRepository

SERVER_SELECTION_TIMEOUT_MS = 15_000
CONNECT_TIMEOUT_MS = 10_000


def _mongo_uri() -> SecretStr:
    raw = os.environ.get("RISK_MONGODB_URI", "")
    if not raw:
        raise ServiceError("MONGODB_NOT_CONFIGURED", "RISK_MONGODB_URI is not set")
    return SecretStr(raw)


def check_topology(client: Any) -> None:
    """Refuse standalone servers. Transactions need a replica set, a sharded
    cluster or Atlas."""
    hello = client.admin.command("hello")
    if not (hello.get("setName") or hello.get("msg") == "isdbgrid"):
        raise ServiceError(
            "MONGODB_TRANSACTIONS_REQUIRED",
            "deployment must be a replica set, sharded cluster or Atlas",
        )


def create_mongo_client(uri: SecretStr) -> Any:
    try:
        from pymongo import MongoClient
    except ImportError as exc:
        raise ServiceError("MONGODB_NOT_CONFIGURED", "install the 'persistence' extra") from exc
    return MongoClient(
        uri.get_secret_value(),
        tz_aware=True,
        serverSelectionTimeoutMS=SERVER_SELECTION_TIMEOUT_MS,
        connectTimeoutMS=CONNECT_TIMEOUT_MS,
    )


def create_repository(backend: Optional[str] = None):
    backend = (backend or os.environ.get("AGENTCIRCUIT_DB_BACKEND", "memory")).strip().lower()
    if backend == "memory":
        return InMemoryRepository()
    if backend != "mongodb":
        raise RepositoryError(f"unknown database backend {backend!r}", code="UNKNOWN_BACKEND")

    uri = _mongo_uri()
    database = os.environ.get("RISK_MONGODB_DATABASE", "")
    if not database:
        raise ServiceError("MONGODB_NOT_CONFIGURED", "RISK_MONGODB_DATABASE is not set")
    try:
        from pymongo.errors import PyMongoError
    except ImportError as exc:
        raise ServiceError("MONGODB_NOT_CONFIGURED", "install the 'persistence' extra") from exc

    client = create_mongo_client(uri)
    try:
        check_topology(client)
        repo = MongoRepository(client, database)
        repo.ensure_indexes()
    except ServiceError:
        client.close()
        raise
    except PyMongoError as exc:
        client.close()
        raise ServiceError("DATABASE_UNAVAILABLE", type(exc).__name__) from exc
    return repo
