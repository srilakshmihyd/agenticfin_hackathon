from __future__ import annotations

import os

from dispute_agent.policy import (
    DEFAULT_COGNEE_DATASET,
    DEFAULT_POLICY_PATH,
    EmbeddingSettings,
    LocalCogneeClient,
    production_policy_retriever,
)


def main() -> int:
    dataset = os.environ.get("COGNEE_DATASET", DEFAULT_COGNEE_DATASET)
    retriever = production_policy_retriever()
    client = retriever.client
    if isinstance(client, LocalCogneeClient):
        actual = client.current_embedding()
    else:
        actual = EmbeddingSettings.from_env()
        raise RuntimeError(
            "Cognee Cloud controls embeddings on the server and its ingestion API cannot "
            "verify this local embedding configuration. Use COGNEE_MODE=local or configure "
            "the tenant server itself."
        )
    text = DEFAULT_POLICY_PATH.read_text(encoding="utf-8")
    client.add(text, dataset)
    client.cognify(dataset)
    print(
        f"Ingested {DEFAULT_POLICY_PATH.name} into Cognee dataset {dataset!r} "
        f"with {actual.provider}:{actual.model} ({actual.dimensions} dimensions)"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

