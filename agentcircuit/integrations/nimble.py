"""External research: scoped public-name lookup only.

- The only input is a name (validated: letters, digits, spaces, . ' - &, at
  most 100 characters). The query goes to one configured search endpoint.
  Arbitrary URL fetch is not exposed.
- Results are UNVERIFIED and are never used for enforcement.
- Live status: UNVERIFIED. This client has not been exercised against the
  live Nimble API. Set RISK_NIMBLE_API_URL and RISK_NIMBLE_API_KEY to use it.

Monk and Cognee are not integrated. Their entry points raise
IntegrationUnavailable explicitly instead of pretending to work.
"""

from __future__ import annotations

import json
import os
import re
import urllib.parse
import urllib.request
from typing import Any

_NAME_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9 .'&\-]{0,99}$")
MAX_RESULTS = 5
MAX_BYTES = 200_000


class IntegrationUnavailable(RuntimeError):
    pass


def lookup_public_name(name: str, *, timeout_s: float = 10.0) -> dict[str, Any]:
    from agentcircuit.risk_payment.tools.registry import ToolError

    if not _NAME_RE.match(name or ""):
        raise ToolError("name contains unsupported characters")
    base = os.environ.get("RISK_NIMBLE_API_URL")
    key = os.environ.get("RISK_NIMBLE_API_KEY")
    if not base or not key:
        raise ToolError("Nimble is not configured (RISK_NIMBLE_API_URL / RISK_NIMBLE_API_KEY)")
    if not base.startswith("https://"):
        raise ToolError("RISK_NIMBLE_API_URL must be https")
    url = base.rstrip("/") + "?" + urllib.parse.urlencode({"query": f'"{name}"', "num_results": MAX_RESULTS})
    req = urllib.request.Request(url, headers={"Authorization": f"Bearer {key}", "Accept": "application/json"})
    try:
        with urllib.request.urlopen(req, timeout=timeout_s) as resp:  # noqa: S310 - fixed configured endpoint
            body = resp.read(MAX_BYTES + 1)
    except Exception as exc:
        raise ToolError(f"Nimble lookup failed: {type(exc).__name__}") from exc
    if len(body) > MAX_BYTES:
        raise ToolError("Nimble response too large")
    try:
        data = json.loads(body)
    except json.JSONDecodeError as exc:
        raise ToolError("Nimble returned non-JSON") from exc
    items = data.get("results") or data.get("organic_results") or []
    results = [
        {"title": str(i.get("title", ""))[:200], "url": str(i.get("url") or i.get("link") or "")[:500],
         "snippet": str(i.get("snippet") or i.get("description") or "")[:500]}
        for i in items[:MAX_RESULTS] if isinstance(i, dict)
    ]
    return {"query": name, "results": results, "status": "UNVERIFIED", "source": "nimble"}


def monk_lookup(*_: Any, **__: Any) -> Any:
    raise IntegrationUnavailable("Monk integration is not available")


def cognee_lookup(*_: Any, **__: Any) -> Any:
    raise IntegrationUnavailable("Cognee integration is not available")
