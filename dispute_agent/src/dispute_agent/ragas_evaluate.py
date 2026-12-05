from __future__ import annotations

import asyncio
import json
import os
from pathlib import Path
from statistics import mean
from typing import Any

from dispute_agent.ragas_export import build_ragas_records


SAMPLE_SIZE = 5


async def evaluate_sample() -> dict[str, Any]:
    """Run real Ragas LLM-judge metrics on a small representative sample."""
    try:
        from openai import AsyncOpenAI
        from ragas.llms import llm_factory
        from ragas.metrics.collections import (
            AnswerCorrectness,
            ContextPrecisionWithReference,
            ContextRecall,
            Faithfulness,
        )
    except ImportError as exc:
        raise RuntimeError("Install the eval extra: pip install -e 'dispute_agent[eval]'") from exc

    api_key = os.environ.get("DISPUTE_LLM_API_KEY", "")
    api_base = os.environ.get("DISPUTE_LLM_BASE_URL", "")
    configured_model = os.environ.get("DISPUTE_LLM_MODEL", "")
    if not api_key or not api_base or not configured_model:
        raise RuntimeError("Qwen API configuration is required for Ragas evaluation")
    model = configured_model.removeprefix("openrouter/")
    client = AsyncOpenAI(api_key=api_key, base_url=api_base, timeout=90.0, max_retries=2)
    llm = llm_factory(model, client=client, adapter="instructor", max_tokens=2_048)
    metrics = {
        "faithfulness": Faithfulness(llm=llm),
        "answer_correctness": AnswerCorrectness(llm=llm, weights=[1.0, 0.0]),
        "context_precision": ContextPrecisionWithReference(llm=llm),
        "context_recall": ContextRecall(llm=llm),
    }

    # One base case per dispute type. The 120-case deterministic suite remains the
    # comprehensive regression gate; this LLM-judge sample limits cost and latency.
    all_records = build_ragas_records()
    records = [all_records[index] for index in (0, 48, 81, 108, 120)]
    values: dict[str, list[float]] = {name: [] for name in metrics}
    failures: list[str] = []
    for row_number, row in enumerate(records):
        common = {
            "user_input": row["user_input"],
            "response": row["response"],
            "retrieved_contexts": row["retrieved_contexts"],
            "reference": row["reference"],
        }
        calls = {
            "faithfulness": {
                key: common[key] for key in ("user_input", "response", "retrieved_contexts")
            },
            "answer_correctness": {
                key: common[key] for key in ("user_input", "response", "reference")
            },
            "context_precision": {
                key: common[key] for key in ("user_input", "reference", "retrieved_contexts")
            },
            "context_recall": {
                key: common[key] for key in ("user_input", "retrieved_contexts", "reference")
            },
        }
        for name, metric in metrics.items():
            try:
                result = await metric.ascore(**calls[name])
                values[name].append(float(result.value))
            except Exception as exc:  # Ragas/provider errors are reported, not hidden.
                failures.append(f"row={row_number} metric={name} error={type(exc).__name__}")

    await client.close()
    return {
        "sample_size": len(records),
        "model": configured_model,
        "scores": {
            name: round(mean(scores), 4) if scores else None for name, scores in values.items()
        },
        "successful_scores": {name: len(scores) for name, scores in values.items()},
        "failures": failures,
    }


def main() -> int:
    report = asyncio.run(evaluate_sample())
    rendered = json.dumps(report, indent=2, sort_keys=True)
    Path("dispute_agent/ragas_metrics.json").write_text(rendered + "\n", encoding="utf-8")
    print(rendered)
    return 0 if not report["failures"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
