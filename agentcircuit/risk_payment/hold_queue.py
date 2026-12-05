"""Durable hold queue with worker leases.

A HELD payment gets a queue entry in the same unit of work as its decision.
Workers claim entries under a time-limited lease. An expired lease can be
re-claimed by another worker, which replays the investigation read-only from
its checkpoint. A worker whose lease is gone cannot finalize.

Nothing here can release a held payment. Completing an entry only means the
investigation finished.
"""

from __future__ import annotations

import uuid
from dataclasses import dataclass
from datetime import datetime, timedelta
from typing import Any, Optional

from agentcircuit.contracts import iso
from agentcircuit.shared.errors import ServiceError


class LeaseLost(ServiceError):
    """The worker no longer holds the lease and must not finalize.

    Code STALE_INVESTIGATION_WORKER, per Mongodb.md."""

    def __init__(self, detail: str = "") -> None:
        super().__init__("STALE_INVESTIGATION_WORKER", detail)


@dataclass(frozen=True)
class Lease:
    run_id: str
    payment_id: str
    investigation_id: str
    worker_id: str
    token: str
    expires_at: str
    attempt: int
    replay: bool


def enqueue(
    uow: Any, *, run_id: str, payment_id: str, investigation_id: str, now: datetime, idempotency_key: str = ""
) -> None:
    uow.put(
        "hold_queue",
        payment_id,
        {
            "run_id": run_id,
            "payment_id": payment_id,
            "idempotency_key": idempotency_key,
            "investigation_id": investigation_id,
            "status": "PENDING",
            "lease_owner": None,
            "lease_token": None,
            "lease_expires_at": None,
            "attempt": 0,
            "enqueued_at": iso(now),
        },
    )


def claim(repository: Any, *, run_id: str, worker_id: str, now: datetime, lease_for: timedelta) -> Optional[Lease]:
    def _claim(uow: Any) -> Optional[Lease]:
        now_s = iso(now)
        ready = uow.find(
            "hold_queue",
            lambda d: d["status"] == "PENDING"
            or (d["status"] == "LEASED" and d["lease_expires_at"] <= now_s),
        )
        if not ready:
            return None
        # Holds placed at the same instant are taken in idempotency-key order. The payment id
        # is a hash of the run id, so breaking the tie on it made the order of investigations,
        # and with it every later decision, depend on the run id and not only on the seed.
        entry = sorted(ready, key=lambda d: (d["enqueued_at"], d.get("idempotency_key", ""), d["payment_id"]))[0]
        replay = entry["status"] == "LEASED"  # previous lease expired
        entry.update(
            status="LEASED",
            lease_owner=worker_id,
            lease_token=uuid.uuid4().hex,
            lease_expires_at=iso(now + lease_for),
            attempt=int(entry["attempt"]) + 1,
        )
        uow.put("hold_queue", entry["payment_id"], entry)
        return Lease(
            run_id=run_id,
            payment_id=entry["payment_id"],
            investigation_id=entry["investigation_id"],
            worker_id=worker_id,
            token=entry["lease_token"],
            expires_at=entry["lease_expires_at"],
            attempt=entry["attempt"],
            replay=replay,
        )

    return repository.atomic(run_id, _claim)


def assert_lease(uow: Any, lease: Lease, now: datetime) -> dict[str, Any]:
    entry = uow.get("hold_queue", lease.payment_id)
    if (
        entry is None
        or entry["status"] != "LEASED"
        or entry["lease_token"] != lease.token
        or entry["lease_expires_at"] <= iso(now)
    ):
        raise LeaseLost(f"worker {lease.worker_id} lost the lease on {lease.payment_id}")
    return entry


def renew(repository: Any, lease: Lease, *, now: datetime, lease_for: timedelta) -> Lease:
    def _renew(uow: Any) -> Lease:
        entry = assert_lease(uow, lease, now)
        entry["lease_expires_at"] = iso(now + lease_for)
        uow.put("hold_queue", lease.payment_id, entry)
        return Lease(**{**lease.__dict__, "expires_at": entry["lease_expires_at"]})

    return repository.atomic(lease.run_id, _renew)


def complete(uow: Any, lease: Lease, *, now: datetime, outcome: str) -> None:
    """Must run in the same unit of work as the finalization it guards."""
    entry = assert_lease(uow, lease, now)
    entry.update(status="DONE", outcome=outcome, completed_at=iso(now))
    uow.put("hold_queue", lease.payment_id, entry)
