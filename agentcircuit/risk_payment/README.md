# Risk & Payment (`agentcircuit/risk_payment/`)

## Entry point

```python
from agentcircuit.risk_payment.gateway import RiskPaymentService, Caller
decision = service.process_transaction(request, caller=caller)
```

`RiskPaymentService` is the only mutation boundary. `Caller` is built by trusted
authentication code, never from request data.

Decisions: `APPROVED/EXECUTED`, `REJECTED/NOT_EXECUTED`, or `HELD/NOT_EXECUTED`
with an `investigation_id`.

## Pipeline

| # | Piece | File |
|---|-------|------|
| 1 | Strict contracts (integer cents, UTC, `extra="forbid"`, simulator labels rejected) | `agentcircuit/contracts.py` |
| 2 | Caller run/ownership checks; run-scoped idempotency bound to the request fingerprint | `gateway.py` |
| 3 | Policy POL-001..005 (funds, ACTIVE accounts, currency, per-payment, daily) | `policy.py` |
| 4 | Bounded temporal multigraph of settled transfers, plus detectors: cycle, fan-in/out, velocity, rapid movement, repeated violations, flagged relationships | `graph.py`, `detectors.py`, `assessment.py` |
| 4b | Heuristic noisy-OR score. Incomplete analysis always holds | `scoring.py` |
| 5 | Ledger: final policy revalidation, debit, credit, transfer and decision in one unit of work. No external calls | `ledger.py` |
| 6 | Run-isolated repository (memory for dev; MongoDB replica set/Atlas with a per-run write fence; no fallback) | `shared/repository.py`, `shared/database.py` |
| 7 | Hold queue with leases; expired lease leads to read-only replay; a lost lease cannot finalize | `hold_queue.py`, `worker.py`, `scripts/worker.py` |
| 8 | Selectable LangGraph or DSPy ReAct investigator; both accept unverified user context, use scoped tools, and share deterministic enforcement | `workflow.py`, `dspy_investigator.py`, `investigation.py` |
| 9 | Read-only, schema-validated, run-scoped tools. Config from `tools.toml`, implementations in `FUNCTIONS` | `tools/` |
| 10 | LiteLLM live transport; explicit offline mock | `shared/model_provider.py` |
| 11 | Code mode: Pyodide in Deno, opt-in, tool bridge, fails closed | `integrations/sandbox.py` |
| 12 | Advisory ML (RF/MLP/GNN, exact cosine similarity), synthetic-trained, UNVERIFIED | `packages/agentcircuit-ml` |
| 13 | Nimble scoped name lookup (UNVERIFIED); Monk/Cognee raise unavailable | `integrations/nimble.py` |
| 14 | Report validation and AML-002 enforcement (2 verified internal patterns + independent re-assessment) | `reports.py` |
| 15 | Review (MAINTAIN_HOLD / REJECT only), restriction (AML-003), recovery (REC-001) | `gateway.py` |
| 16 | Audit events (`emit`) | `shared/observability.py` |

> **Note: Archil as an alternative to Deno (possibility, not implemented).**
> Code mode currently supports only `RISK_SANDBOX_PROVIDER=deno`. Archil could be added
> as another provider in place of Deno. Nothing in this repo integrates with it, and
> its API and isolation guarantees have not been checked. Any provider must keep the
> same contract: opt-in only, tool calls only through the validated bridge, and fail
> closed when unavailable, with no in-process eval/exec and no unrestricted subprocess.

## Events emitted (team log format)

Every event carries `run_id`, `seed` (from `AGENTCIRCUIT_SEED`), a per-process
`seq`, `recorded_at_ns` and `trace_id`. Money fields are integer cents.

- `transaction.received`: one per new payment (pairs with the simulator's `transaction.sent`).
- `risk.decision`: one per payment, with `rule_id`, `sender_id`, `receiver_id` and
  `amount_cents`. Cycles include `data.cycle_account_ids`. APPROVED and REJECTED are
  `terminal: true`. HELD is **not** terminal.
- `risk.resolution`: the terminal event for a held payment that is later rejected
  (AML-002 or a reviewer).
- `ledger.transfer`, `hold.enqueued`, `hold.lease`, `investigation.node`,
  `investigation.tool`, `investigation.report`, `enforcement.decision`,
  `review.decision`, `account.restricted`, `account.recovered`, `run.summary`.

The terminal-event rule is "each transaction gets at most one terminal event".
Payments still HELD have none.

Set `AGENTCIRCUIT_EVENT_LOG=/path/events.jsonl` to write the shared log
(filelock + threading.Lock; the reader skips a partial last line).

## Invariants

- Models, ML scores and similarity are advisory. Enforcement reads only
  deterministic policy and VERIFIED internal evidence.
- A held payment is never released by timeout, escalation, a model
  recommendation or account recovery. No code path moves HELD to APPROVED.
- No in-process eval/exec, and no unrestricted subprocess. The only subprocess is
  `deno run` with fixed flags and `--allow-read` limited to the Pyodide assets.
- Credentials are redacted from events. Prompts and model reasoning are not logged.

## Running

```bash
uv venv .venv && uv pip install --python .venv/bin/python -e '.[dev]' -e packages/agentcircuit-ml
.venv/bin/python -m pytest -q
```

## Status (evidence-based)

| Item | Status |
|------|--------|
| Gateway, policy, detectors, ledger, hold queue, investigator (mock model), review/recovery | Covered by local tests (in-memory backend) |
| Code mode (Deno 2.6.7 + Pyodide 0.29.4) | Exercised locally: bridge calls, schema rejection and blocked network |
| MongoDB backend | Live tests pass against a test database (`tests/test_live_mongodb.py`, `AGENTCIRCUIT_LIVE_MONGODB=1`). MongoDBSaver resume with a real model is not exercised |
| Live investigation (LiteLLM + MongoDB) | `tests/test_live_investigation.py` passes with the `.env` model: a single-pattern hold stays HELD with a valid report, and a cycle + flagged-relationship hold is rejected under AML-002. Single runs only; model output can vary |
| Nimble | Unverified live. The endpoint URL is configuration (`RISK_NIMBLE_API_URL`) |
| ML weights | Synthetic-trained (`python -m agentcircuit_ml.train`, seed 7). Not validated on real data |
