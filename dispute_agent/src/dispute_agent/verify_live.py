from __future__ import annotations

from dispute_agent.contracts import DisputeType
from dispute_agent.model import production_llm_provider
from dispute_agent.policy import production_policy_retriever


def main() -> int:
    cognee = production_policy_retriever()
    hits = cognee.search(DisputeType.PROCESSING_ERROR, "I was debited twice")
    print(
        f"Cognee OK: provider={cognee.name} embedding={cognee.embedding_identity} "
        f"policies={[hit.policy_id for hit in hits]}"
    )

    llm = production_llm_provider()
    kind = llm.classify(
        {
            "dispute_id": "connectivity-check",
            "payment_id": "connectivity-check",
            "complaint": "I was debited twice",
            "claimed_type": None,
        },
        timeout_s=30.0,
    )
    print(f"LLM OK: provider={llm.name} classification={kind.value}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

