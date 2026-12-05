"""Hold-queue worker.

Usage:
    AGENTCIRCUIT_DB_BACKEND=mongodb RISK_MONGODB_URI=... AGENTCIRCUIT_MODEL=mock \
        python scripts/worker.py --run-id RUN --worker-id w1 [--once]

The in-memory backend is per-process, so this CLI is only useful with
MongoDB. Tests drive agentcircuit.risk_payment.worker.process_one directly.
"""

from __future__ import annotations

import argparse
import os
import sys
import time
from datetime import timedelta
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from agentcircuit.contracts import utcnow  # noqa: E402
from agentcircuit.shared.database import create_repository  # noqa: E402
from agentcircuit.shared.model_provider import create_model_provider  # noqa: E402
from agentcircuit.risk_payment.tools.registry import ToolRegistry  # noqa: E402
from agentcircuit.risk_payment.worker import process_one  # noqa: E402
from agentcircuit.risk_payment.workflow import Investigator, create_checkpointer  # noqa: E402


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--run-id", required=True)
    ap.add_argument("--worker-id", required=True)
    ap.add_argument("--lease-seconds", type=int, default=300)
    ap.add_argument("--poll-seconds", type=float, default=2.0)
    ap.add_argument("--once", action="store_true")
    args = ap.parse_args()

    repository = create_repository()
    if repository.backend == "memory":
        print("warning: in-memory backend is per-process; use mongodb for a real worker", file=sys.stderr)
    checkpointer_kind = "mongodb" if repository.backend == "mongodb" else "memory"
    mongo_client = None
    if checkpointer_kind == "mongodb":
        from pymongo import MongoClient

        mongo_client = MongoClient(os.environ["RISK_MONGODB_URI"])
    investigator = Investigator(
        repository=repository,
        model=create_model_provider(),
        registry=ToolRegistry.load(),
        checkpointer=create_checkpointer(checkpointer_kind, mongo_client=mongo_client),
        clock=utcnow,
    )
    while True:
        result = process_one(
            repository=repository, investigator=investigator, run_id=args.run_id,
            worker_id=args.worker_id, clock=utcnow, lease_for=timedelta(seconds=args.lease_seconds),
        )
        if result:
            print(f"{result.payment_id}: status={result.status} action={result.action} "
                  f"attempt={result.attempt} replay={result.replay} lease_lost={result.lease_lost}")
        if args.once:
            return 0
        if result is None:
            time.sleep(args.poll_seconds)


if __name__ == "__main__":
    raise SystemExit(main())
