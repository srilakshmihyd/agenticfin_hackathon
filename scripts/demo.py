"""AgentCircuit risk section: end-to-end demo.

    python scripts/demo.py                 # MongoDB test database (default, see below) + mock model
    python scripts/demo.py --memory        # in-memory backend, no database needed
    python scripts/demo.py --model deepseek   # live investigator model

It drives the real RiskPaymentService, worker and investigator with a simulated
clock, then recomputes the headline checks from the audit log. Nothing here is a
mock of the pipeline: only the model is the offline mock, and the data is made up.

MongoDB is the default and needs RISK_MONGODB_URI and RISK_MONGODB_DATABASE in the environment (for
example `set -a; . ./.env; set +a`). It writes under a unique demo- run ID in
RISK_MONGODB_DATABASE and deletes its own run afterwards. If MongoDB is not configured the
demo stops with an error; it does not fall back to memory unless you pass --memory.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import uuid
from datetime import datetime, timedelta, timezone
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from agentcircuit.contracts import Account, PaymentRequest, Role  # noqa: E402
from agentcircuit.shared.model_provider import LiteLLMProvider, MockModelProvider  # noqa: E402
from agentcircuit.risk_payment.dspy_investigator import DSPyInvestigator  # noqa: E402
from agentcircuit.shared.observability import read_events, trace_for  # noqa: E402
from agentcircuit.shared.checkpointing import create_checkpointer  # noqa: E402
from agentcircuit.risk_payment.gateway import Caller, RiskPaymentService, ReviewError  # noqa: E402
from agentcircuit.risk_payment.tools.registry import ToolRegistry  # noqa: E402
from agentcircuit.risk_payment.worker import process_one  # noqa: E402
from agentcircuit.risk_payment.workflow import Investigator  # noqa: E402

START = datetime(2026, 12, 5, 12, 0, tzinfo=timezone.utc)


class Clock:
    def __init__(self) -> None:
        self.now = START

    def __call__(self) -> datetime:
        return self.now

    def advance(self, **kw: int) -> None:
        self.now += timedelta(**kw)


def heading(text: str) -> None:
    print(f"\n{'=' * 78}\n{text}\n{'=' * 78}")


def money(cents: int) -> str:
    return f"${cents / 100:,.2f}"


def show(label: str, d) -> None:
    extra = []
    if d.rule_ids:
        extra.append("rule " + ",".join(d.rule_ids))
    if d.reason_codes:
        extra.append(",".join(d.reason_codes))
    if d.investigation_id:
        extra.append("investigation " + d.investigation_id[:14])
    print(f"  {label:<34} -> {d.decision.value:<8} / {d.execution.value:<12} {' | '.join(extra)}")


def snapshot_db(repo, run: str) -> dict:
    """Every record of the run, grouped by collection. Read-only."""
    from agentcircuit.shared.repository import COLLECTIONS

    out: dict = {}
    with repo.read(run) as uow:
        for coll in sorted(COLLECTIONS):
            docs = uow.find(coll)
            if docs:
                out[coll] = docs
    return out


DEMO_PREFIX = "demo-"


def delete_run(repo, run: str) -> None:
    """Delete one demo run. Refuses anything that is not a demo run."""
    from agentcircuit.shared.repository import COLLECTIONS

    if not run.startswith(DEMO_PREFIX):
        raise ValueError(f"refusing to delete non-demo run {run!r}")
    for coll in COLLECTIONS:
        repo._db[coll].delete_many({"simulation_run_id": run})
    repo._db["simulation_runs"].delete_one({"_id": run})


def delete_kept_run(repo, pointer: Path) -> None:
    try:
        old = json.loads(pointer.read_text()).get("run_id", "")
    except (OSError, json.JSONDecodeError):
        return
    if old:
        delete_run(repo, old)
        print(f"  (removed previous kept run {old})")


def make_repo(use_mongo: bool):
    from agentcircuit.shared.database import create_repository

    if not use_mongo:
        return create_repository("memory"), None
    db = os.environ.get("RISK_MONGODB_DATABASE")
    if not db:
        sys.exit("MongoDB is the default backend and needs RISK_MONGODB_DATABASE (or pass --memory)")
    return create_repository("mongodb"), db


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--memory", action="store_true", help="use the in-memory backend instead of MongoDB")
    ap.add_argument("--mongo", action="store_true", help=argparse.SUPPRESS)  # kept for old command lines; now the default
    ap.add_argument("--keep", action="store_true",
                    help="MongoDB only: leave this run in the test database so the UI can read it live; "
                         "the next --keep run deletes the previous kept run")
    ap.add_argument("--log", default="demo_events.jsonl", help="audit log path (default: demo_events.jsonl)")
    ap.add_argument("--model", default="mock", choices=["mock", "deepseek", "dspy"],
                    help="investigator: mock, deepseek (LiteLLM), or dspy (DSPy ReAct)")
    ap.add_argument("--description", default="", help="user-provided advisory investigation context")
    args = ap.parse_args()
    if args.memory and args.mongo:
        sys.exit("--memory and --mongo conflict")
    args.mongo = not args.memory
    if args.model == "deepseek" and not os.environ.get("RISK_LLM_MODEL"):
        sys.exit("--model deepseek needs RISK_LLM_MODEL in the environment")
    if args.model == "dspy" and not (os.environ.get("RISK_DSPY_MODEL") or os.environ.get("RISK_LLM_MODEL")):
        sys.exit("--model dspy needs RISK_DSPY_MODEL or RISK_LLM_MODEL in the environment")

    if args.keep and not args.mongo:
        sys.exit("--keep only makes sense with MongoDB (not --memory)")
    log = Path(args.log)
    pointer = Path(str(log) + ".run.json")
    log.unlink(missing_ok=True)
    Path(str(log) + ".db.json").unlink(missing_ok=True)
    os.environ["AGENTCIRCUIT_EVENT_LOG"] = str(log)
    os.environ["AGENTCIRCUIT_SEED"] = "7"

    run = f"demo-{uuid.uuid4().hex[:8]}"
    repo, _ = make_repo(args.mongo)
    if args.mongo:
        delete_kept_run(repo, pointer)  # the previous kept run, if any
    pointer.unlink(missing_ok=True)
    clock = Clock()
    svc = RiskPaymentService(repo, clock=clock)
    admin = Caller("admin", run, frozenset({Role.ADMIN}))
    reviewer = Caller("reviewer-1", run, frozenset({Role.REVIEWER}))
    registry = ToolRegistry.load()
    if args.model == "dspy":
        investigator = DSPyInvestigator(repository=repo, registry=registry, clock=clock,
                                        user_description=args.description)
    else:
        investigator = Investigator(
            repository=repo,
            model=LiteLLMProvider(os.environ["RISK_LLM_MODEL"], max_tokens=800) if args.model == "deepseek" else MockModelProvider(),
            registry=registry, checkpointer=create_checkpointer("memory"), clock=clock,
            user_description=args.description,
        )
    keys = iter(range(1, 1000))

    def pay(sender: str, receiver: str, cents: int, key: str | None = None):
        req = PaymentRequest(
            run_id=run, idempotency_key=key or f"demo-{next(keys)}", sender_account_id=sender,
            receiver_account_id=receiver, amount_cents=cents, currency="USD", requested_at=clock(),
        )
        caller = Caller(f"agent-{sender}", run, frozenset({Role.AGENT}), frozenset({sender}))
        return svc.process_transaction(req, caller=caller)

    def balances() -> dict[str, int]:
        with repo.read(run) as uow:
            return {a["account_id"]: a["balance_cents"] for a in uow.find("accounts")}

    try:
        print(f"AgentCircuit risk demo | run {run} | backend {repo.backend} | model {args.model}")

        heading("1. Setup: seven accounts, $10,000.00 each")
        names = ["alice", "bob", "carol", "dave", "erin", "frank", "grace"]
        for n in names:
            svc.open_account(Account(run_id=run, account_id=n, agent_id=f"agent-{n}", currency="USD",
                                     balance_cents=1_000_000), caller=admin)
        total = sum(balances().values())
        print(f"  total money in the system: {money(total)}")

        heading("2. Normal payments, policy rejection, idempotency")
        show("alice -> grace  $120.00", pay("alice", "grace", 12_000))
        show("grace -> alice  $5,000,000 (too big)", pay("grace", "alice", 500_000_000))
        first = pay("alice", "grace", 2_500, key="retry-me")
        replay = pay("alice", "grace", 2_500, key="retry-me")
        show("alice -> grace  $25.00 (key retry-me)", first)
        show("same request again (replay)", replay)
        print(f"  replay returned the identical decision: {first == replay}; alice debited once: "
              f"{money(balances()['alice'])}")

        heading("3. A circular flow is HELD, with no debit")
        clock.advance(minutes=30)
        show("bob   -> carol  $500.00", pay("bob", "carol", 50_000))
        clock.advance(minutes=20)
        show("carol -> alice  $500.00", pay("carol", "alice", 50_000))
        clock.advance(minutes=1)
        before = balances()
        ring = pay("alice", "bob", 50_000)
        show("alice -> bob    $500.00 (closes loop)", ring)
        print(f"  balances unchanged by the held payment: {balances() == before}")

        heading("4. A reviewer-flagged relationship is HELD on a single pattern")
        svc.flag_relationship(run_id=run, sender="dave", receiver="erin", reason="prior case 41", caller=reviewer)
        clock.advance(minutes=5)
        flagged = pay("dave", "erin", 7_500)
        show("dave  -> erin   $75.00", flagged)

        heading("5. The worker investigates the held payments (mock model)")
        while True:
            clock.advance(minutes=1)
            res = process_one(repository=repo, investigator=investigator, run_id=run,
                              worker_id="worker-1", clock=clock)
            if res is None:
                break
            label = "cycle + rapid movement" if res.payment_id == ring.payment_id else "flagged relationship"
            print(f"  {label:<26} investigation {res.status:<10} enforcement {res.action}")
        with repo.read(run) as uow:
            for name, d in (("ring payment", ring), ("flagged payment", flagged)):
                dec = uow.get("decisions", d.payment_id)
                print(f"  {name:<16} now {dec['decision']:<8} rule {','.join(dec['rule_ids'])}: {dec['reason'][:60]}")
        print("  Two independently verified internal patterns justify AML-002. One does not.")

        heading("6. Reviewer actions: no release exists")
        try:
            svc.review_held_payment(run_id=run, payment_id=flagged.payment_id, action="RELEASE",
                                    reason="looks fine", caller=reviewer)
        except ReviewError as exc:
            print(f"  RELEASE refused: {exc}")
        kept = svc.review_held_payment(run_id=run, payment_id=flagged.payment_id, action="MAINTAIN_HOLD",
                                       reason="need documents", caller=reviewer)
        print(f"  MAINTAIN_HOLD -> {kept.decision.value}")
        rej = svc.review_held_payment(run_id=run, payment_id=flagged.payment_id, action="REJECT",
                                      reason="no documents provided", caller=reviewer)
        print(f"  REJECT        -> {rej.decision.value}/{rej.execution.value}")

        heading("7. Restriction and recovery")
        rid = svc.restrict_account(run_id=run, account_id="frank", reason="manual review", evidence_ids=[],
                                   caller=reviewer)
        show("frank -> grace  $10.00 (restricted)", pay("frank", "grace", 1_000))
        try:
            svc.recover_account(run_id=run, account_id="frank", evidence_ids=[], caller=reviewer)
        except ReviewError as exc:
            print(f"  recovery without evidence refused: {exc}")
        att = svc.attest_restriction(run_id=run, restriction_id=rid, summary="cleared by reviewer", caller=reviewer)
        svc.recover_account(run_id=run, account_id="frank", evidence_ids=[att], caller=reviewer)
        show("frank -> grace  $10.00 (recovered)", pay("frank", "grace", 1_000))

        heading("8. Checks recomputed from the audit log")
        events = list(read_events(log))
        terminal: dict[str, int] = {}
        for e in events:
            if e["terminal"]:
                terminal[e["transaction_id"]] = terminal.get(e["transaction_id"], 0) + 1
        received = {e["transaction_id"] for e in events if e["event_type"] == "transaction.received"}
        decided = {e["transaction_id"] for e in events if e["event_type"] == "risk.decision"}
        checks = [
            ("money is conserved", sum(balances().values()) == total),
            ("each transaction has at most one final decision", all(v == 1 for v in terminal.values())),
            ("every received transaction got a decision", received == decided),
            ("no held payment was ever approved", not any(
                e["decision"] == "APPROVED" for e in events
                if e["transaction_id"] in {ring.payment_id, flagged.payment_id}
                and e["event_type"] in ("risk.decision", "risk.resolution", "ledger.transfer"))),
            ("held payments moved no money", not any(
                e["event_type"] == "ledger.transfer" for e in events
                if e["transaction_id"] in {ring.payment_id, flagged.payment_id})),
        ]
        for name, ok in checks:
            print(f"  [{'PASS' if ok else 'FAIL'}] {name}")
        print(f"  {len(events)} events written to {log} (credentials redacted, no prompts)")

        heading("9. Database state at the end")
        snap = snapshot_db(repo, run)
        print(f"  backend: {repo.backend} | run {run}")
        for coll, docs in snap.items():
            print(f"  {coll:<22} {len(docs):>3} record(s)")
        print("  account balances:")
        for a in sorted(snap.get("accounts", []), key=lambda d: d["account_id"]):
            print(f"    {a['account_id']:<8} {money(a['balance_cents']):>12}  {a['account_status']}")
        if args.keep:
            pointer.write_text(json.dumps({"run_id": run, "database": os.environ["RISK_MONGODB_DATABASE"]}))
            print(f"  run {run} KEPT in MongoDB database {os.environ['RISK_MONGODB_DATABASE']} (UI reads it live)")
        snap_path = Path(str(log) + ".db.json")
        snap_path.write_text(json.dumps({"backend": repo.backend, "run_id": run, "collections": snap},
                                        indent=1, default=str))
        print(f"  snapshot written to {snap_path} (the UI's Database tab reads it)")

        print("\n  Trace of the ring payment:")
        for e in trace_for(events, transaction_id=ring.payment_id):
            print(f"    {e['event_type']:<22} {e['decision']:<22} {e['reason_code']}")
        return 0 if all(ok for _, ok in checks) else 1
    finally:
        if args.mongo:
            if not args.keep:
                delete_run(repo, run)
            repo._client.close()


if __name__ == "__main__":
    raise SystemExit(main())
