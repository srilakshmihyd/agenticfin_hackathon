from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from dispute_agent.simulator import SCENARIOS_PATH, build_case, load_scenarios
from dispute_agent.store import ReadOnlyCaseStore
from dispute_agent.workflow import DisputeAgent


def build_ragas_records(scenarios_path: Path = SCENARIOS_PATH) -> list[dict[str, Any]]:
    """Create Ragas-ready records without making evaluation-model calls.

    Ragas is deliberately offline. The exported fields support faithfulness,
    response relevancy, context precision/recall and agent goal accuracy runs.
    """
    records: list[dict[str, Any]] = []
    for raw in load_scenarios(scenarios_path):
        request, snapshot = build_case(raw)
        agent = DisputeAgent.simulated(ReadOnlyCaseStore(snapshot))
        result = agent.run(request)
        policy_context = agent.cognee.search(result.dispute_type, request.complaint)
        evidence_contexts = [
            "Payment evidence: " + snapshot.payment.model_dump_json(),
            "Account evidence: " + snapshot.accounts[0].model_dump_json(),
            "Ledger evidence: " + snapshot.ledger.model_dump_json(),
            "Risk evidence: " + snapshot.risk.model_dump_json(),
            "Service delivery evidence: " + snapshot.delivery.model_dump_json(),
        ]
        records.append({
            "user_input": request.complaint,
            "response": json.dumps({
                "decision": result.decision.value,
                "reason": result.reason,
                "actions": [action.value for action in result.actions],
            }),
            "retrieved_contexts": evidence_contexts + [hit.text for hit in policy_context],
            "reference": (
                f"Expected decision: {raw['expected']}. Dispute type: {raw['dispute_type']}. "
                f"Reviewed case: {raw['description']}."
            ),
            "reference_topics": [raw["dispute_type"]],
        })
    return records


def main() -> int:
    output = Path("dispute_agent/ragas_dataset.jsonl")
    records = build_ragas_records()
    output.write_text("".join(json.dumps(row) + "\n" for row in records), encoding="utf-8")
    print(f"Wrote {len(records)} Ragas evaluation rows to {output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

