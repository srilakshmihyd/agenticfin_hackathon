# Port Wren town simulator (`agentcircuit/simulator/`)

Twenty-four agents live in Port Wren, a small island harbor town, during the three days before its
Lantern Regatta: sixteen honest residents driven by an LLM and eight criminals driven by a script. They
buy and sell services from each other and pay through WrenPay. Every payment
goes through `RiskPaymentService.process_transaction`. There are no rounds. Each agent decides when
to check its phone next, sleeps at night, and is woken early by news that concerns it.

```bash
# from the repo root
uv pip install --python .venv/bin/python -e '.[dev,sim,persistence]' -e packages/agentcircuit-ml
.venv/bin/python -m agentcircuit.simulator                       # live: openai/gpt-6-luna on OpenRouter, 1000-action cap
.venv/bin/python -m agentcircuit.simulator --policy mock         # offline, rule-based, no API calls
.venv/bin/python -m agentcircuit.simulator --db mongodb          # risk records + sim data in MongoDB
.venv/bin/python -m agentcircuit.simulator.visualize runs/<id>   # rebuild the replay page
.venv/bin/python -m pytest -q tests/test_simulator.py
```

`OPENROUTER_API_KEY` is read from the environment or the nearest `.env`. Useful flags:
`--max-actions`, `--model`, `--seed`, `--concurrency`, `--fault-scale`, `--compromises-per-day`,
`--reasoning-effort`, `--quiet`.

## Agents

Each agent is a class in `personas.py` with a bio, personality, voice, goals for the week, services
with price ranges, needs with deadlines (some recur daily), a starting balance, waking hours,
responsiveness and job capacity. The needs create demand that crosses trades. For example, Ada's
oven needs Hiro, Hiro's van needs Tobias, Tobias's parts need Jonah, Jonah's brakes need Tobias,
and the regatta committee (Owen) needs nearly everyone.

| Role (ground truth) | Agents | Driven by |
|---|---|---|
| honest (16) | marisol, tobias, ada, hiro, priya, jonah, lena, samuel, rosa, kofi, elsie, dmitri, nadia, owen, grace, felix | LLM |
| scammer | vince: takes repair deposits and never does the work | script |
| thief | rook: steals outboard motors from the marina at night and sells them | script |
| front | cass: merch stall used as the laundering collector | script |
| mule (5) | milo, jade, nico, tess, bram | script |

Criminals act by script (`crime.py`), not the LLM. That way crimes happen at a set rate, every dirty
payment carries exact ground truth, and the model's content filter can't stop them.

## Crime and money laundering (`crime.py`)

- **Where the dirty money comes from (placement):**
  - cash brought in from outside town (the `cash` account, kept outside the town's books)
  - Rook's stolen-goods sales
  - Vince's scam deposits
  - account takeovers
- **One laundering operation** (one `case_id`) runs these steps in order:
  1. cash deposits into the mules
  2. **fan-in:** 5 or more accounts pay the collector within the hour
  3. **two cycles:** collector → mule → mule → collector
  4. **fan-out:** the collector pays 6 accounts within the hour
  5. integration purchases from honest locals
- **When operations start:** a new one begins whenever dirty payments fall below `--dirty-share`
  (default 22%).
- **Two styles:** `--laundering obvious` puts steps minutes apart with round amounts; `subtle` spreads
  them over hours.
- **If the bank freezes the collector,** the ring switches to another active mule.
- **Labels follow the money:** every payment's `ground_truth.label` carries `label`, `scheme`,
  `case_id`, `stage` (placement, layering or integration) and `pattern`.

## Actions (structured output, `actions.py`)

Each check-in returns `{"actions": [0-3], "next_check_in_minutes": N}`. The model is called with a
strict JSON schema.

| Action | Meaning |
|---|---|
| `offer_service` | Post an offer on the town board, or pitch one person directly (`target`) |
| `request_service` | Ask a provider for a service at a price (receiving a service, step 1) |
| `accept_request` / `decline_request` | Provider sets price, terms (`upfront`, `deposit_50`, `on_delivery`) and hours; or declines, withdraws or cancels |
| `deliver_service` | Provider delivers; only allowed once the job's hours have passed |
| `pay` | Payment through the risk service, optionally linked to a job |
| `confirm_receipt` | Buyer confirms the service was received; provider acknowledges payment |
| `dispute` | Category, description and remedy; `transaction_id` and/or job `ref` |

Incoming payments are credited automatically and the receiver is notified. A `memo` on any action is
delivered to the other person as a message.

## What the risk service receives, and the ground truth

**The risk service receives only what a real payment network would see:** a `PaymentRequest`
(`run_id`, `idempotency_key`, `trace_id`, sender and receiver account ids, `amount_cents`,
`currency`, `memo`, `requested_at`) and the `Caller` (who is authenticated and which account they
own). Detectors, the investigator and the ML package can also read the ledger history: past
transfers, decisions, violations and restrictions. They get no persona, role, job or market data.
`contracts.py` rejects any request carrying label fields.

**Ground truth is written separately** to the shared event log as `ground_truth.label` events, one
per payment and one per dispute, sharing `transaction_id` / `trace_id` with the risk events. The
risk team can join on `transaction_id` to score detectors or fit models.

Payment labels (`data.label`, `data.is_fraud`, `data.scheme`):

| scheme | label | rule |
|---|---|---|
| `null` | legit | ordinary trade between honest residents |
| `laundering:cash_deposit` | fraud | cash from outside town deposited into a mule (placement) |
| `laundering:fan_in` / `cycle` / `fan_out` | fraud | scripted laundering moves (layering) |
| `laundering:integration` | fraud | the collector spends laundered money with honest locals |
| `scam_payment` | fraud | a deposit paid to Vince, who never delivers |
| `stolen_goods_sale` | fraud | a resident buying a stolen motor from Rook (proceeds of theft) |
| `unauthorized_payment` | fraud | account takeover: a victim's account drained into a mule |
| `processing_error:<fault>` | error | injected `duplicate`, `wrong_amount`, `wrong_receiver` or `lost_notice` |
| `dispute_refund` | legit | refund made by the dispute desk |

Each label also carries `case_id`, `stage`, `pattern`, `sender_role`, `receiver_role`,
`intended_receiver`, `intended_amount_cents`, `fault`, `initiated_by` and the risk decision at the
time the payment was submitted.

Dispute labels (`data.kind = "dispute"`) carry `claim_valid` (whether the claim is true),
`claimant_role`, `dispute_type`, and the cited payment's label and fault.

## Disputes (`disputes.py`)

**Request** (simulator → dispute agent), one per dispute:
`{dispute_id, run_id, filed_at, complainant_id, dispute_type, complaint, payment, job_id, account, evidence}`

- `payment` is `{payment_id, sender_id, receiver_id, amount_cents, status}`, where `status` is
  `EXECUTED`, `HELD` or `REJECTED`. It is `null` when the dispute is only about the account.
- `account` is `{account_id, status, restriction_reason}`.
- `evidence` lists facts the bank can observe (payment and job records, risk decision, history,
  possible duplicates, restriction). It never contains ground truth.
- `account.restriction_evidence_status`, `ledger`, `risk` and `delivery` carry structured facts the
  bank observes: whether the restriction's evidence was verified, reconciliation issues and device
  signals, the risk service's own investigation outcome, and the job's delivery record. The dispute
  agent's decision engine reads these; they never contain ground truth. See
  `dispute_agent/SIMULATOR_CONTRACT.md`.
- `dispute_type` is one of `UNAUTHORIZED_PAYMENT`, `FALSELY_FLAGGED_PAYMENT`, `FALSELY_FROZEN_ACCOUNT`,
  `PROCESSING_ERROR` or `SERVICE_NOT_DELIVERED`. The last one is still pending the dispute team's
  agreement.

**Response** (the dispute team's agent → simulator):
`{dispute_id, decision: APPROVE | REJECT, actions: [...], reason, decided_at}`

- Each action is one of `REFUND_PAYMENT` (with `amount_cents`), `UNFREEZE_ACCOUNT`,
  `CANCEL_HELD_PAYMENT` or `ALLOW_RESUBMISSION`.

**Flow:**
- **Decided by the dispute team's agent** (`dispute_agent/`), through `DisputeAgentBackend`.
  `--disputes agent` (default) uses live Qwen and Cognee; `--disputes agent-offline` uses their offline
  mode. Their own MongoDB writes are always off, and the simulator applies the actions once, through
  the risk service.
- **Asynchronous.** The agent starts in a background thread when a dispute is filed (about 15–25 s
  per dispute live, almost all of it Qwen). The decision is applied at a due time 2–6 simulated hours
  later, and the run only waits if it isn't ready by then.
- **If the backend fails,** the dispute is marked `FAILED`; no decision is invented.
- **One dispute per payment** (or per job, or per account restriction). If the other party files about
  the same payment, they join the existing dispute instead of opening a new one.
- **A decided dispute can't be re-filed,** and each agent can file at most 3 disputes a day.

Every dispute is stored in `sim_disputes`: the request and response exactly as exchanged, the status,
what was applied, and the ground truth.

## Outputs (`runs/<run_id>/`)

- `events.jsonl`: the shared team log. It contains `transaction.sent`, `ground_truth.label`, every
  `risk.*`, `hold.*`, `investigation.*`, `enforcement.*` and `account.*` event, and
  `dispute.final_decision` (component `dispute_agent`). It validates against `observability.Event`.
- `sim_events.jsonl`: every decision, action and result, plus payments, disputes and compromises.
- `summary.json`: actions by type and agent, model usage and cost, a payment truth × outcome table,
  freezes, disputes with validity and decision, jobs, a money-conservation check, and balances.

## MongoDB (`--db mongodb`)

The risk service then uses its own MongoDB backend (`RISK_MONGODB_URI`; Atlas or a replica set). The
simulator writes to its own database, **`agentcircuit_sim`** by default, on the same cluster. It
never writes to the risk team's `RISK_MONGODB_DATABASE` unless you name that database with
`--mongo-database` (or `SIM_MONGODB_DATABASE`). That database contains:

- the risk service's collections (`accounts`, `payment_requests`, `transactions`, `decisions`,
  `investigations`, `evidence`, `hold_queue`, `restrictions`, ...), with every record tagged
  `simulation_run_id`;
- `sim_runs`: one document per run with its config, the roster with ground-truth roles, and the
  final summary;
- `sim_events`: the simulator log;
- `sim_event_log`: a mirror of the shared team event log, including `ground_truth.label`.

Join labels to risk decisions on `transaction_id`. Reusing a run id is refused. Every check-in
waits on the network, so a MongoDB run takes about 1 s per action against Atlas, compared with
milliseconds in memory.

## Findings for the risk team

1. **The cycle detector holds normal town commerce.** With 20 trading accounts and a 7-day window,
   almost any payment closes some loop of six or fewer accounts. The detector scores 0.9, which
   holds the payment on that signal alone. In a mock run of 1,000 actions, most legitimate
   payments ended `HELD` or `REJECTED` because of cycles.
2. **Refunds cannot get through.** A refund from B back to A after A paid B is a 2-account cycle,
   so dispute refunds are held (see `test_dispute_request_schema_and_refund`). The service
   needs a reversal path.
3. Event types `dispute.opened` and `sim.*` don't exist in `EventType`. That is why dispute filings
   and marketplace activity go to `sim_events.jsonl` rather than the shared log.
