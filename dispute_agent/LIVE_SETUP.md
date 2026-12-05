# Live integration checklist

The agent is complete and tested with protocol-compatible LLM and Cognee
simulators. Live mode intentionally fails closed unless both services are present.

## Cognee

Required environment values:

```bash
COGNEE_MODE=local
COGNEE_DATASET=agentcircuit-dispute-policies-bge-base-en-v1-5
COGNEE_LOCAL_ROOT=dispute_agent/.cognee
EMBEDDING_PROVIDER=fastembed
EMBEDDING_MODEL=BAAI/bge-base-en-v1.5
EMBEDDING_DIMENSIONS=768
```

Local mode is required when the application must prove the exact embedding model.
The hosted tenant API does not expose a per-ingestion embedding override.

Once reachable, ingest policies:

```bash
python3 -m pip install -e 'dispute_agent[knowledge]'
set -a; source dispute_agent/.env; set +a
PYTHONPATH=dispute_agent/src python3 -m dispute_agent.ingest_policies
```

## Qwen

Required environment values:

```bash
DISPUTE_LLM_PROVIDER=qwen
DISPUTE_LLM_MODEL=openrouter/qwen/qwen3-30b-a3b-instruct-2507
DISPUTE_LLM_BASE_URL=https://openrouter.ai/api/v1
DISPUTE_LLM_API_KEY=your-openrouter-key
DISPUTE_LLM_ENABLE_THINKING=false
```

This exact Instruct 2507 model is non-thinking and supports tool calls through OpenRouter.

Install the live transport:

```bash
python3 -m pip install -e 'dispute_agent[live]'
```

## Verify both services

```bash
set -a; source dispute_agent/.env; set +a
PYTHONPATH=dispute_agent/src python3 -m dispute_agent.verify_live
```

The command prints provider names and retrieved policy IDs. It never prints keys.

## Payment data

The existing `RiskPaymentService.dispute_handoff()` payload is supported by
`handoff.py`. The current handoff does not include authorization logs, ledger
reconciliation, or complete restriction evidence. The caller must supply those
read-only facts to `snapshot_from_handoff()`. If the dispute agent runs as a separate
service, this will require a read-only internal payment-data endpoint; if it runs in
the same process, a repository-backed `ReadOnlyCaseStore` adapter is enough.

