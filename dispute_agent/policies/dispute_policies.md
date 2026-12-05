# AgentCircuit dispute policies

These policies are deliberately small and deterministic for the hackathon demo.

## DSP-001 Unauthorized payment

Dispute-Type: UNAUTHORIZED_PAYMENT

Approve only when the complainant is an authorized party, identity is verified,
and internal authorization evidence confirms that the payment was unauthorized.
Keep a compromised account restricted until account recovery is separately
completed. Reject when authorization evidence is unknown or conflicting.

## DSP-002 Falsely flagged payment

Dispute-Type: FALSELY_FLAGGED_PAYMENT

Approve when a held or rejected payment is supported as legitimate and the original
risk evidence is invalid or stale. Valid risk evidence keeps the original decision.
Incomplete detector output requires rejection. Approval cancels the old held
attempt and allows resubmission; it does not execute the held payment.

## DSP-003 Falsely frozen account

Dispute-Type: FALSELY_FROZEN_ACCOUNT

Approve account recovery only when the account is currently restricted and evidence
for the current restriction is invalid, stale, or belongs to another account or run.
Valid restriction evidence keeps the restriction. Missing or conflicting evidence
requires rejection.

## DSP-004 Processing error

Dispute-Type: PROCESSING_ERROR

Approve when internal ledger reconciliation confirms a duplicate debit, missing
credit, wrong amount, wrong receiver, wrong currency, or another bookkeeping error.
A matching ledger rejects the claim. Incomplete reconciliation requires rejection.

## DSP-005 Insufficient evidence rejection

Dispute-Type: ALL

Reject a case when identity is not verified, required records are missing,
evidence conflicts, the model cites evidence it was not issued, or the deterministic
confidence score is below the automatic-approval threshold. This agent has no
human-review or escalation outcome.

## DSP-006 Service not delivered

Dispute-Type: SERVICE_NOT_DELIVERED

Approve only when independent merchant, fulfillment, booking, or delivery evidence
confirms that the paid goods or service were not delivered. Verified delivery or
service completion requires rejection. A customer statement or unverified upload
alone is not sufficient for approval. Missing, unverified, or conflicting delivery
evidence also requires rejection.

