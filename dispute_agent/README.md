# AgentCircuit Dispute Agent

AgentCircuit Dispute Agent is an evidence-grounded financial dispute resolution
system designed to investigate payment and account complaints safely,
consistently, and transparently.

Resolving a financial dispute normally requires an operations team to inspect
payment records, account status, risk signals, ledger reconciliation, customer
evidence, delivery records, and financial policies. This process can be slow,
expensive, and inconsistent. The Dispute Agent automates this investigation while
preventing an LLM from independently moving money or changing customer accounts.

## What the project does

The agent supports five dispute categories:

- Unauthorized payments
- Falsely flagged payments
- Falsely frozen accounts
- Payment-processing errors
- Paid services or goods not delivered

For every dispute, the system:

1. Receives a structured dispute message from the simulator.
2. Validates the dispute, payment, account, and simulation run.
3. Collects payment, account, ledger, risk, delivery, and submitted evidence
   through read-only tools.
4. Searches the relevant financial dispute policies using Cognee.
5. Uses an LLM to orchestrate tools and produce a cited structured analysis.
6. Verifies that the model cited only evidence and policies returned by the tools.
7. Calculates a confidence score.
8. Uses deterministic Python rules to make the final `APPROVE` or `REJECT`
   decision.
9. Optionally applies the approved action to MongoDB.

Possible actions include:

- Refunding a payment
- Unfreezing an account
- Cancelling a held payment
- Allowing a customer to resubmit a rejected payment

The public simulator interface accepts one message per dispute and returns one
binary decision message. See [`SIMULATOR_CONTRACT.md`](SIMULATOR_CONTRACT.md) for
the exact input/output JSON and the `process_simulator_message` entry point.

## Core design

The project uses a hybrid architecture:

```text
Simulator dispute
      ↓
Input and authorization validation
      ↓
LangGraph investigation workflow
      ↓
Read-only evidence tools
      ↓
Cognee policy retrieval
      ↓
LLM structured analysis
      ↓
Citation and confidence validation
      ↓
Deterministic decision rules
      ↓
APPROVE or REJECT
      ↓
Optional MongoDB action execution
```

The LLM helps understand complaints, select tools, organize evidence, retrieve
policies, and produce explanations. It does not directly decide how money moves.
Final approval and rejection behavior is controlled by deterministic Python rules.

## Safety features

- Investigation tools are read-only.
- Every tool is scoped to the current dispute and simulation run.
- Cross-payment tool access is rejected.
- The model can cite only issued evidence and policy IDs.
- Missing or conflicting evidence fails closed to rejection.
- Approved MongoDB actions are run-scoped and transactional where supported.
- Actions are idempotent, preventing duplicate refunds.
- Every applied action creates an audit record.
- Rejected disputes cannot contain financial actions.
- Sensitive information and API keys are excluded from traces.

## MongoDB integration

MongoDB stores the financial simulation records and receives approved dispute
actions. The action executor can:

- Reverse an executed payment
- Update sender and receiver balances
- Create refund transaction records
- Unfreeze restricted accounts
- Close payment holds and investigations
- Record resubmission authorization
- Create idempotency and audit records

The configured database is currently `simulation_2`.

In the present implementation, dispute evidence is supplied in the simulator
message and stored in an in-memory read-only case snapshot. MongoDB is used for
approved action execution, but the investigation tools do not yet fetch their
evidence directly from MongoDB.

A future production improvement is to add a read-only MongoDB case adapter that
independently loads payment, account, ledger, risk, and delivery records from
`simulation_2`.

## Technology stack

- Python
- Pydantic for strict contracts and validation
- LangGraph for the investigation workflow
- LiteLLM for model integration
- Qwen as the currently configured live model
- Cognee for financial-policy retrieval
- BAAI BGE Base embeddings
- MongoDB for financial records and action execution
- Streamlit for the monitoring dashboard
- Pytest for automated testing
- Ragas for offline response-quality evaluation

Gemini 4 Hydrogen is planned as a replacement for Qwen, but it is not connected
in the current code yet.

## Dashboard

The Streamlit dashboard provides visibility into:

- Disputes filed
- Approved and rejected disputes
- Correct and incorrect decisions based on simulator labels
- Refunds ordered, completed, or stopped by risk controls
- Accounts unfrozen
- Actions requested by the dispute agent
- Final decision reasons
- End-to-end event traces

The dashboard reads simulator event logs. It does not currently query MongoDB
directly.

## Validation results

The project includes:

- 147 deterministic dispute scenarios
- Coverage across all five dispute categories
- 181 passing automated tests
- Tool-scope and access-control tests
- Citation-validation tests
- Read-only workflow tests
- MongoDB action and idempotency tests
- Missing-configuration and failure-handling tests

The deterministic test suite currently reports complete scenario accuracy. These
results validate the controlled workflow, not the accuracy of a future production
model or real-world data integration.

## Project value

The Dispute Agent demonstrates how AI can be used in financial operations without
giving a probabilistic model uncontrolled access to money. It can help financial
institutions resolve disputes faster, reduce manual investigation work, produce
consistent decisions, provide understandable explanations, improve auditability,
prevent hallucinated evidence, protect against duplicate financial actions, and
scale dispute handling safely.

## Short pitch

> AgentCircuit Dispute Agent is an evidence-grounded fintech investigation system
> that combines LLM tool orchestration with deterministic financial controls. It
> investigates disputes, retrieves policies, validates citations, makes controlled
> approval or rejection decisions, and safely applies refunds or account
> corrections through transactional, idempotent MongoDB operations.

## Run the simulations

From the repository root:

```bash
PYTHONPATH=dispute_agent/src python3 -m dispute_agent.simulator
```

Run the tests:

```bash
PYTHONPATH=dispute_agent/src python3 -m pytest dispute_agent/tests -q
```

The catalog contains 49 reviewed templates expanded into 147 wording and amount
variants. Generate the deterministic verification metrics with:

```bash
PYTHONPATH=dispute_agent/src python3 -m dispute_agent.evaluation
```

## Live Qwen

The simulations use a protocol-compatible LLM simulator, so no credentials are
required. A configured LLM is mandatory for a live run. Install the `live` extra
and configure the open-weight Qwen model through OpenRouter:

```bash
pip install -e 'dispute_agent[live]'
export DISPUTE_LLM_PROVIDER='qwen'
export DISPUTE_LLM_MODEL='openrouter/qwen/qwen3-30b-a3b-instruct-2507'
export DISPUTE_LLM_BASE_URL='https://openrouter.ai/api/v1'
export DISPUTE_LLM_API_KEY='...'
```

The live model is still read-only. Final recommendations are produced by the same
deterministic decision engine.

## Cognee

The offline tests use a protocol-compatible Cognee simulator over the policy source
file. Production uses local Cognee so the embedding model can be fixed and verified.
To ingest the policy file with BGE Base:

```bash
pip install -e 'dispute_agent[knowledge]'
export COGNEE_MODE='local'
export EMBEDDING_PROVIDER='fastembed'
export EMBEDDING_MODEL='BAAI/bge-base-en-v1.5'
export EMBEDDING_DIMENSIONS='768'
PYTHONPATH=dispute_agent/src python3 -m dispute_agent.ingest_policies
```

Cognee is policy memory only. Transaction and ledger facts always come from the
case store/payment system.

See [`LIVE_SETUP.md`](LIVE_SETUP.md) for the exact Cognee/Qwen variables and the
combined live verification command.

## Ragas dataset

Export all simulated cases in Ragas-ready JSONL format:

```bash
PYTHONPATH=dispute_agent/src python3 -m dispute_agent.ragas_export
```

Run the real Qwen-judged Ragas sample:

```bash
PYTHONPATH=dispute_agent/src python3 -m dispute_agent.ragas_evaluate
```

See [`EVALUATION.md`](EVALUATION.md) for current scores and how to interpret them.

## Observability

Set `DISPUTE_TRACE_PATH=dispute_agent/traces.jsonl` to emit one secret-free JSON
trace per run. Each trace includes providers, embedding identity, latency, LLM
turns, tool coverage, evidence/policy IDs, citation validity, confidence components,
decision, corrections and errors. Complaint text, account records and API keys are
not logged.

