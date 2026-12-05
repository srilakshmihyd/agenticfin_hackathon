# Standalone Dispute Agent

An evidence-grounded dispute investigator for five AgentCircuit dispute types,
including paid services or goods that were not delivered. It is isolated from the
existing risk/payment package. With `DISPUTE_APPLY_MONGO_ACTIONS=true`, an approved
action is applied atomically to MongoDB: refunds reverse the executed transfer,
unfreezes reactivate the account, held payments are cancelled, and resubmission is
authorized on the old rejected attempt.

The public simulator interface accepts one message per dispute and returns one
binary decision message. See [`SIMULATOR_CONTRACT.md`](SIMULATOR_CONTRACT.md) for
the exact input/output JSON and the `process_simulator_message` entry point.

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

