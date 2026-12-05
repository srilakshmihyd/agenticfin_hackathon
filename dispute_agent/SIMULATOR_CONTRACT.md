# Simulator ↔ dispute agent contract

The simulator sends one JSON message per dispute. Values below are examples;
the field structure is the reusable contract.

## Input: simulator → dispute agent

```json
{
  "dispute_id": "D-7",
  "run_id": "sim3-town-1000",
  "filed_at": "2026-12-11T14:05:00Z",
  "complainant_id": "acct-marisol",
  "dispute_type": "FALSELY_FROZEN_ACCOUNT",
  "complaint": "My account was frozen this morning. I only sell fish.",
  "payment": {
    "payment_id": "pay-123",
    "sender_id": "acct-marisol",
    "receiver_id": "acct-felix",
    "amount_cents": 27500,
    "status": "HELD"
  },
  "account": {
    "account_id": "acct-marisol",
    "status": "RESTRICTED",
    "restriction_reason": "unresolved risk signals on pay-123"
  },
  "evidence": [
    {
      "evidence_id": "ev-1",
      "kind": "job_record",
      "description": "J-12: Felix ordered fish for $275, delivered Thu 10:05"
    }
  ]
}
```

Rules:

- `dispute_type`: `UNAUTHORIZED_PAYMENT`, `FALSELY_FLAGGED_PAYMENT`,
  `FALSELY_FROZEN_ACCOUNT`, `PROCESSING_ERROR`, or `SERVICE_NOT_DELIVERED`.
- `payment.status`: `EXECUTED`, `HELD`, or `REJECTED`.
- `payment` may be `null` only for `FALSELY_FROZEN_ACCOUNT`.
- Agent account identifiers must start with `acct-`.
- `filed_at` must include a timezone.
- `evidence` contains bank/simulator-held facts and is treated as verified input.
- Optional structured facts, all observed by the bank (never simulator ground truth). When
  present they fill the case snapshot the decision engine reads; when absent it stays
  `INCOMPLETE`/`UNKNOWN`:
  - `account.restriction_evidence_status`: `VALID` (restriction rests on verified risk patterns),
    `INVALID` (the investigation could not verify them) or `UNKNOWN`.
  - `ledger`: `{status: MATCH | CONFIRMED_ERROR | INCOMPLETE, authorization: AUTHORIZED |
    UNAUTHORIZED | UNKNOWN | CONFLICTING, identity_verified, issues: [..], detail}`. `issues` lists
    reconciliation findings (duplicate, wrong receiver, overpayment, failed credit notice);
    `authorization` comes from device and session signals.
  - `risk`: `{assessment_status: VALID | INVALID | INCOMPLETE, risk_score (0-1), verified_patterns,
    detail}`, taken from the risk service's own investigation of the payment.
  - `delivery`: `{status: DELIVERED | NOT_DELIVERED | INCOMPLETE | CONFLICTING, evidence_verified,
    promised_by, delivered_at, detail}`, taken from the job record.

## Output: dispute agent → simulator

```json
{
  "dispute_id": "D-7",
  "decision": "APPROVE",
  "actions": [
    {"type": "UNFREEZE_ACCOUNT"}
  ],
  "reason": "Evidence for the current account restriction is invalid.",
  "decided_at": "2026-12-11T16:40:00Z",
  "confidence": {
    "evidence_support": 1.0,
    "ledger_confirmation": 1.0,
    "policy_support": 1.0,
    "information_complete": 1.0,
    "total": 1.0
  },
  "evidence_ids": ["ev-1"],
  "policy_ids": ["DSP-003", "DSP-005"]
}
```

Rules:

- `decision` is only `APPROVE` or `REJECT`.
- Allowed action types are `REFUND_PAYMENT`, `UNFREEZE_ACCOUNT`,
  `CANCEL_HELD_PAYMENT`, and `ALLOW_RESUBMISSION`.
- `REFUND_PAYMENT` includes `amount_cents` copied from the input payment.
- Rejected disputes return an empty action list.
- `confidence`, `evidence_ids`, and `policy_ids` are optional diagnostics.
- When `DISPUTE_APPLY_MONGO_ACTIONS=true`, all approved actions are applied in one
  scoped MongoDB transaction:
  - `REFUND_PAYMENT` reverses the approved transfer, updates both balances, and
    writes complete refund payment, decision, transaction, idempotency and audit records.
  - `UNFREEZE_ACCOUNT` changes `RESTRICTED` to `ACTIVE`, clears and closes the
    restriction, and writes an audit record.
  - `CANCEL_HELD_PAYMENT` changes the old held attempt and decision to `REJECTED`,
    closes its queue entry and investigation, and writes an audit record.
  - `ALLOW_RESUBMISSION` records authorization to submit a new payment attempt;
    it never executes the old held payment.
- Every action is idempotent. A retry returns the original result without moving
  money or changing the account twice.

## Python entry point

```python
from dispute_agent import process_simulator_message

output = process_simulator_message(input_payload, production=True)
payload = output.model_dump(mode="json", exclude_none=True)
```
