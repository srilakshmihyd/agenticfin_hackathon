from __future__ import annotations

import asyncio
import json
import os
import re
import ssl
import uuid
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Protocol
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen

import certifi

from dispute_agent.contracts import DisputeType

DEFAULT_POLICY_PATH = Path(__file__).resolve().parents[2] / "policies" / "dispute_policies.md"
DEFAULT_COGNEE_DATASET = "agentcircuit-dispute-policies-binary-bge-base-en-v1-5"
APPROVED_EMBEDDING_PROVIDER = "fastembed"
APPROVED_EMBEDDING_MODEL = "BAAI/bge-base-en-v1.5"
APPROVED_EMBEDDING_DIMENSIONS = 768


class PolicyError(RuntimeError):
    pass


@dataclass(frozen=True)
class PolicyHit:
    policy_id: str
    text: str
    source: str


@dataclass(frozen=True)
class EmbeddingSettings:
    provider: str
    model: str
    dimensions: int

    @classmethod
    def from_env(cls) -> "EmbeddingSettings":
        try:
            dimensions = int(
                os.environ.get("EMBEDDING_DIMENSIONS", str(APPROVED_EMBEDDING_DIMENSIONS))
            )
        except ValueError as exc:
            raise PolicyError("EMBEDDING_DIMENSIONS must be an integer") from exc
        settings = cls(
            provider=os.environ.get("EMBEDDING_PROVIDER", APPROVED_EMBEDDING_PROVIDER),
            model=os.environ.get("EMBEDDING_MODEL", APPROVED_EMBEDDING_MODEL),
            dimensions=dimensions,
        )
        expected = (
            APPROVED_EMBEDDING_PROVIDER,
            APPROVED_EMBEDDING_MODEL,
            APPROVED_EMBEDDING_DIMENSIONS,
        )
        if (settings.provider, settings.model, settings.dimensions) != expected:
            raise PolicyError(
                "The dispute policy index must use "
                f"{expected[0]}:{expected[1]} with {expected[2]} dimensions"
            )
        return settings


class PolicyRetriever(Protocol):
    name: str

    def search(self, dispute_type: DisputeType, complaint: str) -> list[PolicyHit]: ...


class SimulatedCogneePolicyRetriever:
    """Deterministic Cognee test double backed by the exact policy source file.

    It exists only for offline simulation. Real runtime construction uses
    ``CogneePolicyRetriever`` and fails if Cognee is not configured.
    """

    name = "cognee-simulator"

    def __init__(self, path: Path = DEFAULT_POLICY_PATH) -> None:
        self.path = path
        self._policies = self._parse(path.read_text(encoding="utf-8"))

    @staticmethod
    def _parse(text: str) -> list[tuple[str, str, str]]:
        parts = re.split(r"(?m)^##\s+", text)
        out: list[tuple[str, str, str]] = []
        for part in parts[1:]:
            title, _, body = part.partition("\n")
            policy_id = title.split(maxsplit=1)[0]
            match = re.search(r"(?m)^Dispute-Type:\s*([A-Z_]+)\s*$", body)
            applies = match.group(1) if match else "ALL"
            out.append((policy_id, applies, body.strip()))
        return out

    def search(self, dispute_type: DisputeType, complaint: str) -> list[PolicyHit]:
        del complaint
        return [
            PolicyHit(pid, text, f"{self.name}:{self.path.name}")
            for pid, applies, text in self._policies
            if applies in (dispute_type.value, "ALL")
        ]


class CogneeClient:
    """Small client for Cognee's add, cognify and search API endpoints."""

    name = "cognee-cloud"
    embedding_identity = "server-controlled"

    def __init__(self, base_url: str, api_key: str = "", *, timeout_s: float = 30.0) -> None:
        if not base_url:
            raise PolicyError("COGNEE_API_URL is required")
        self.base_url = base_url.rstrip("/")
        self.api_key = api_key
        self.timeout_s = timeout_s

    @classmethod
    def from_env(cls) -> "CogneeClient":
        return cls(os.environ.get("COGNEE_API_URL", ""), os.environ.get("COGNEE_API_KEY", ""))

    def _request(self, path: str, body: bytes, content_type: str) -> Any:
        headers = {"Content-Type": "application/json"}
        headers["Content-Type"] = content_type
        if self.api_key:
            headers["X-Api-Key"] = self.api_key
        req = Request(
            f"{self.base_url}/api/v1/{path.lstrip('/')}",
            data=body,
            headers=headers,
            method="POST",
        )
        try:
            tls_context = ssl.create_default_context(cafile=certifi.where())
            with urlopen(req, timeout=self.timeout_s, context=tls_context) as resp:  # noqa: S310
                raw = resp.read().decode("utf-8")
        except (HTTPError, URLError, TimeoutError) as exc:
            raise PolicyError(f"Cognee {path} failed: {type(exc).__name__}") from exc
        return json.loads(raw) if raw else {}

    def _post(self, path: str, body: dict[str, Any]) -> Any:
        return self._request(path, json.dumps(body).encode("utf-8"), "application/json")

    def add(self, text: str, dataset: str) -> Any:
        # Cognee's add endpoint accepts multipart file uploads plus datasetName.
        boundary = f"----agentcircuit-{uuid.uuid4().hex}"
        chunks = [
            f"--{boundary}\r\nContent-Disposition: form-data; name=\"datasetName\"\r\n\r\n{dataset}\r\n".encode(),
            (
                f"--{boundary}\r\nContent-Disposition: form-data; name=\"data\"; "
                "filename=\"dispute_policies.md\"\r\nContent-Type: text/markdown\r\n\r\n"
            ).encode(),
            text.encode("utf-8"),
            f"\r\n--{boundary}--\r\n".encode(),
        ]
        return self._request("add", b"".join(chunks), f"multipart/form-data; boundary={boundary}")

    def cognify(self, dataset: str) -> Any:
        return self._post("cognify", {"datasets": [dataset]})

    def search(self, query: str, dataset: str) -> Any:
        return self._post(
            "search",
            {"query": query, "search_type": "CHUNKS", "datasets": [dataset], "top_k": 8},
        )


class LocalCogneeClient:
    """In-process Cognee configured with the approved open-weight embedder."""

    name = "cognee-local-bge"

    def __init__(self, settings: EmbeddingSettings, root: Path) -> None:
        self.settings = settings
        self.root = root.resolve()
        self.embedding_identity = (
            f"{settings.provider}:{settings.model}:{settings.dimensions}"
        )

    @classmethod
    def from_env(cls) -> "LocalCogneeClient":
        root = Path(
            os.environ.get(
                "COGNEE_LOCAL_ROOT",
                str(Path(__file__).resolve().parents[2] / ".cognee"),
            )
        )
        return cls(EmbeddingSettings.from_env(), root)

    @staticmethod
    def _run(awaitable: Any) -> Any:
        try:
            asyncio.get_running_loop()
        except RuntimeError:
            return asyncio.run(awaitable)
        raise PolicyError("Local Cognee sync adapter cannot run inside an active event loop")

    def _configure(self) -> Any:
        try:
            import cognee
        except ImportError as exc:
            raise PolicyError(
                "Local Cognee is not installed; run pip install -e 'dispute_agent[knowledge]'"
            ) from exc

        system_root = self.root / "system"
        data_root = self.root / "data"
        system_root.mkdir(parents=True, exist_ok=True)
        data_root.mkdir(parents=True, exist_ok=True)
        cognee.config.system_root_directory(str(system_root))
        cognee.config.data_root_directory(str(data_root))
        cognee.config.set_embedding_config(
            {
                "embedding_provider": self.settings.provider,
                "embedding_model": self.settings.model,
                "embedding_dimensions": self.settings.dimensions,
            }
        )

        llm_provider = os.environ.get("DISPUTE_LLM_PROVIDER", "")
        llm_model = os.environ.get("DISPUTE_LLM_MODEL", "")
        if llm_provider:
            cognee.config.set_llm_provider(llm_provider)
        if llm_model:
            cognee.config.set_llm_model(llm_model)
        if llm_provider == "anthropic" and os.environ.get("ANTHROPIC_API_KEY"):
            cognee.config.set_llm_api_key(os.environ["ANTHROPIC_API_KEY"])
        elif os.environ.get("DISPUTE_LLM_API_KEY"):
            cognee.config.set_llm_api_key(os.environ["DISPUTE_LLM_API_KEY"])
        if os.environ.get("DISPUTE_LLM_BASE_URL"):
            cognee.config.set_llm_endpoint(os.environ["DISPUTE_LLM_BASE_URL"])
        try:
            cognee_llm_max_tokens = int(os.environ.get("COGNEE_LLM_MAX_TOKENS", "4096"))
        except ValueError as exc:
            raise PolicyError("COGNEE_LLM_MAX_TOKENS must be an integer") from exc
        cognee.config.set_llm_config({
            "llm_max_completion_tokens": cognee_llm_max_tokens,
            # Cognee 1.6's native plain-text connection test does not forward
            # llm_max_completion_tokens, so pass the LiteLLM argument explicitly.
            "llm_args": {"max_tokens": cognee_llm_max_tokens},
        })
        return cognee

    def current_embedding(self) -> EmbeddingSettings:
        cognee = self._configure()
        actual = EmbeddingSettings(
            provider=str(cognee.config.get("embedding_provider")),
            model=str(cognee.config.get("embedding_model")),
            dimensions=int(cognee.config.get("embedding_dimensions")),
        )
        if actual != self.settings:
            raise PolicyError(f"Cognee embedding configuration mismatch: {actual}")
        return actual

    def add(self, text: str, dataset: str) -> Any:
        cognee = self._configure()
        return self._run(cognee.add(text, dataset_name=dataset))

    def cognify(self, dataset: str) -> Any:
        cognee = self._configure()
        return self._run(cognee.cognify(datasets=[dataset], run_in_background=False))

    def search(self, query: str, dataset: str) -> Any:
        cognee = self._configure()
        return self._run(
            cognee.search(
                query_text=query,
                query_type=cognee.SearchType.CHUNKS,
                datasets=[dataset],
                top_k=8,
            )
        )


class CogneePolicyRetriever:
    """Required production policy retriever backed by Cognee."""

    def __init__(
        self,
        client: CogneeClient | LocalCogneeClient,
        dataset: str = DEFAULT_COGNEE_DATASET,
    ) -> None:
        self.client = client
        self.dataset = dataset
        self.name = client.name
        self.embedding_identity = client.embedding_identity

    def search(self, dispute_type: DisputeType, complaint: str) -> list[PolicyHit]:
        raw = self.client.search(
            f"Policies for {dispute_type.value}. Complaint: {complaint}", self.dataset
        )
        chunks = raw if isinstance(raw, list) else raw.get("results", raw.get("data", []))
        if not isinstance(chunks, list):
            raise PolicyError("Cognee returned an unsupported search response")
        hits: list[PolicyHit] = []
        applicable = {
            DisputeType.UNAUTHORIZED_PAYMENT: {"DSP-001", "DSP-005"},
            DisputeType.FALSELY_FLAGGED_PAYMENT: {"DSP-002", "DSP-005"},
            DisputeType.FALSELY_FROZEN_ACCOUNT: {"DSP-003", "DSP-005"},
            DisputeType.PROCESSING_ERROR: {"DSP-004", "DSP-005"},
            DisputeType.SERVICE_NOT_DELIVERED: {"DSP-006", "DSP-005"},
        }[dispute_type]
        for item in chunks:
            text = item if isinstance(item, str) else str(item.get("text") or item.get("content") or item)
            ids = re.findall(r"\bDSP-\d{3}\b", text)
            for pid in ids:
                if pid in applicable:
                    hits.append(PolicyHit(pid, text, f"cognee:{self.dataset}"))
        if not hits:
            raise PolicyError("Cognee returned no citable dispute policy")
        unique: dict[str, PolicyHit] = {hit.policy_id: hit for hit in hits}
        return list(unique.values())


def production_policy_retriever() -> CogneePolicyRetriever:
    """Production factory: Cognee is mandatory and there is no local fallback."""
    mode = os.environ.get("COGNEE_MODE", "cloud").lower()
    dataset = os.environ.get("COGNEE_DATASET", DEFAULT_COGNEE_DATASET)
    if mode == "local":
        client: CogneeClient | LocalCogneeClient = LocalCogneeClient.from_env()
    elif mode == "cloud":
        client = CogneeClient.from_env()
    else:
        raise PolicyError("COGNEE_MODE must be 'local' or 'cloud'")
    return CogneePolicyRetriever(client, dataset)

