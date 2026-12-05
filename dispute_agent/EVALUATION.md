# Dispute agent evaluation

## Coverage

The suite starts from 49 reviewed evidence templates and expands each into three
presentation variants, for 147 total cases:

- Unauthorized payment: 33
- Falsely flagged payment: 30
- Falsely frozen account: 27
- Processing error: 30
- Service not delivered: 27
- Expected approve: 69
- Expected reject: 78

The variants change complaint wording and payment amounts while preserving the
reviewed evidence outcome. Additional unit tests cover invalid tool arguments,
cross-payment access, invalid complainants, missing configuration, read-only
behavior, embedding enforcement and secret-free traces.

## Deterministic regression results

Latest verified result: 147/147 scenarios and 181/181 tests passed.

| Metric | Score |
| --- | ---: |
| Decision accuracy | 1.0000 |
| Required-tool coverage | 1.0000 |
| Citation-gate accuracy | 1.0000 |
| Policy context precision | 1.0000 |
| Policy context recall | 1.0000 |
| Invalid-scope guard accuracy | 1.0000 |
| Rejection accuracy | 1.0000 |
| Mean confidence | 0.9126 |

These are controlled regression results using deterministic integration doubles.
They prove code-path behavior, not production-model accuracy.

## Ragas results

Ragas 0.4.4 evaluated five representative cases using
`Qwen3-30B-A3B-Instruct-2507` as the LLM judge:

| Ragas metric | Score |
| --- | ---: |
| Faithfulness | 0.7810 |
| Answer correctness | 0.6945 |
| Context precision | 0.8199 |
| Context recall | 1.0000 |

Retrieval is strong. The lower faithfulness and answer-correctness scores indicate
that explanation wording is the main improvement area. Approval/rejection remains
guarded by deterministic evidence rules, citation validation and the 0.85 automatic
decision threshold.

The evaluator samples all five dispute types. All 20 metric evaluations completed
successfully with no failures.

## Commands

```bash
.venv/bin/python -m pytest dispute_agent/tests -q
.venv/bin/python -m dispute_agent.simulator
.venv/bin/python -m dispute_agent.evaluation
set -a; source dispute_agent/.env; set +a
.venv/bin/python -m dispute_agent.ragas_evaluate
```

Ragas writes its latest machine-readable result to `dispute_agent/ragas_metrics.json`.
The file is ignored by Git because evaluator scores can change across model/provider
versions.
