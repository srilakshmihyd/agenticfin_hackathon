"""Decision policies: what an agent does when it checks in.

- OpenRouterPolicy: one chat completion per check-in, structured JSON output.
- MockPolicy: offline rule-based stand-in for tests and dry runs (no API calls).
"""

from __future__ import annotations

import asyncio
import json
import random
import re
from typing import TYPE_CHECKING, Any, Optional, Protocol

from pydantic import ValidationError

from agentcircuit.simulator.actions import DECISION_SCHEMA, Action, AgentDecision
from agentcircuit.simulator.personas import TownAgent

if TYPE_CHECKING:
    from agentcircuit.simulator.observe import Observation

OPENROUTER_URL = "https://openrouter.ai/api/v1"


class PolicyFatal(RuntimeError):
    """Stop the run (bad key, unknown model, too many consecutive failures)."""


class Policy(Protocol):
    usage: dict[str, Any]

    async def decide(self, agent: TownAgent, obs: "Observation") -> AgentDecision: ...


def _json_from(text: str) -> str:
    text = (text or "").strip()
    fenced = re.search(r"```(?:json)?\s*(\{.*\})\s*```", text, re.S)
    if fenced:
        return fenced.group(1)
    start, end = text.find("{"), text.rfind("}")
    return text[start:end + 1] if start != -1 and end > start else text


class OpenRouterPolicy:
    def __init__(self, *, model: str, api_key: str, concurrency: int = 8, timeout_s: float = 90.0,
                 temperature: Optional[float] = 0.8, reasoning_effort: Optional[str] = None,
                 max_tokens: int = 2500) -> None:
        from openai import AsyncOpenAI

        # A key that is not an OpenRouter key ("sk-or-...") is sent to OpenAI directly: same
        # SDK, default endpoint, and the model id without OpenRouter's "openai/" prefix.
        self.direct = not api_key.startswith("sk-or-")
        self.model = model.removeprefix("openai/") if self.direct else model
        self.client = AsyncOpenAI(base_url=None if self.direct else OPENROUTER_URL, api_key=api_key,
                                  timeout=timeout_s, max_retries=2,
                                  default_headers={"X-Title": "agentcircuit-town-sim"})
        self.sem = asyncio.Semaphore(concurrency)
        self.temperature = temperature
        self.reasoning_effort = reasoning_effort
        self.max_tokens = max_tokens
        self.response_mode = "json_schema"  # falls back to json_object if the model rejects schemas
        self.consecutive_errors = 0
        self.consecutive_flags = 0
        self.usage: dict[str, Any] = {"calls": 0, "prompt_tokens": 0, "completion_tokens": 0, "cost_usd": 0.0,
                                      "errors": 0, "invalid_json": 0, "response_mode": self.response_mode}

    def _response_format(self) -> dict[str, Any]:
        if self.response_mode == "json_schema":
            return {"type": "json_schema",
                    "json_schema": {"name": "agent_decision", "strict": True, "schema": DECISION_SCHEMA}}
        return {"type": "json_object"}

    async def _complete(self, messages: list[dict[str, str]]) -> Any:
        kwargs: dict[str, Any] = {"model": self.model, "messages": messages,
                                  "response_format": self._response_format()}
        if self.direct:  # OpenAI's own names for the same settings; it reports no cost
            kwargs["max_completion_tokens"] = self.max_tokens
            if self.reasoning_effort:
                kwargs["reasoning_effort"] = self.reasoning_effort
            elif self.temperature is not None:
                kwargs["temperature"] = self.temperature
        else:
            kwargs["max_tokens"] = self.max_tokens
            if self.temperature is not None:
                kwargs["temperature"] = self.temperature
            extra: dict[str, Any] = {"usage": {"include": True}}
            if self.reasoning_effort:
                extra["reasoning"] = {"effort": self.reasoning_effort}
            kwargs["extra_body"] = extra
        async with self.sem:
            resp = await self.client.chat.completions.create(**kwargs)
        self.usage["calls"] += 1
        u = resp.usage
        if u is not None:
            self.usage["prompt_tokens"] += u.prompt_tokens or 0
            self.usage["completion_tokens"] += u.completion_tokens or 0
            cost = getattr(u, "cost", None) or (u.model_extra or {}).get("cost")
            if cost:
                self.usage["cost_usd"] += float(cost)
        return resp

    async def decide(self, agent: TownAgent, obs: "Observation") -> AgentDecision:
        import openai

        messages = [{"role": "system", "content": obs.system}, {"role": "user", "content": obs.text}]
        for attempt in range(3):
            try:
                resp = await self._complete(messages)
            except openai.PermissionDeniedError as exc:
                if "flagged" not in str(exc).lower():
                    raise PolicyFatal(f"OpenRouter refused the request: {exc}") from exc
                # Content moderation refused this one prompt: the agent skips this check-in.
                flagged = self.usage.setdefault("flagged_by_agent", {})
                flagged[agent.agent_id] = flagged.get(agent.agent_id, 0) + 1
                self.consecutive_flags += 1
                if self.consecutive_flags >= 15:
                    raise PolicyFatal(f"{self.consecutive_flags} consecutive moderation refusals: {exc}") from exc
                return AgentDecision(actions=[], next_check_in_minutes=60)
            except (openai.AuthenticationError, openai.NotFoundError) as exc:
                raise PolicyFatal(f"OpenRouter refused the request ({type(exc).__name__}): {exc}") from exc
            except openai.BadRequestError as exc:
                if self.response_mode == "json_schema":
                    self.response_mode = self.usage["response_mode"] = "json_object"
                    continue
                raise PolicyFatal(f"OpenRouter rejected the request: {exc}") from exc
            except (openai.APIError, asyncio.TimeoutError) as exc:
                self.usage["errors"] += 1
                self.consecutive_errors += 1
                if self.consecutive_errors >= 8:
                    raise PolicyFatal(f"{self.consecutive_errors} consecutive API failures; last: {exc}") from exc
                return AgentDecision(actions=[], next_check_in_minutes=45)
            self.consecutive_errors = self.consecutive_flags = 0
            content = resp.choices[0].message.content if resp.choices else ""
            try:
                return AgentDecision.model_validate_json(_json_from(content or ""))
            except (ValidationError, json.JSONDecodeError) as exc:
                self.usage["invalid_json"] += 1
                samples = self.usage.setdefault("invalid_samples", [])
                if len(samples) < 5:
                    samples.append({"agent": agent.agent_id, "error": str(exc)[:300], "content": (content or "")[:500]})
                messages = messages + [
                    {"role": "assistant", "content": content or ""},
                    {"role": "user", "content": f"That was not valid for the schema ({str(exc)[:300]}). "
                                                "Reply again with only the JSON object."},
                ]
        return AgentDecision(actions=[], next_check_in_minutes=60)


class MockPolicy:
    """Rule-based stand-in. Reads the structured observation, not the text."""

    def __init__(self, seed: int = 0) -> None:
        self.rng = random.Random(seed)
        self.usage: dict[str, Any] = {"calls": 0, "prompt_tokens": 0, "completion_tokens": 0, "cost_usd": 0.0,
                                      "errors": 0, "invalid_json": 0, "response_mode": "mock"}

    async def decide(self, agent: TownAgent, obs: "Observation") -> AgentDecision:
        self.usage["calls"] += 1
        acts: list[Action] = []
        rng = self.rng
        honest = agent.honest

        def add(**kw: Any) -> None:
            if len(acts) < 3:
                acts.append(Action(**kw))

        if obs.frozen:
            if "account_falsely_frozen" not in obs.open_dispute_keys:
                add(type="dispute", dispute_category="account_falsely_frozen", remedy="unfreeze_account",
                    dispute_description="My account was frozen but I have done nothing wrong.")
            return AgentDecision(actions=acts, next_check_in_minutes=rng.randint(60, 180))

        for p in obs.unrecognized:
            if p.payment_id not in obs.open_dispute_keys:
                add(type="dispute", dispute_category="unauthorized_payment", transaction_id=p.payment_id,
                    remedy="refund", dispute_description=f"I did not send {p.payment_id}.")
        for p in obs.suspicious_errors:
            if p.payment_id not in obs.open_dispute_keys and rng.random() < 0.7:
                add(type="dispute", dispute_category="processing_error", transaction_id=p.payment_id,
                    remedy="correct_error", dispute_description=f"{p.payment_id} looks wrong.")

        for r in obs.incoming_requests:
            if honest or rng.random() < 0.9:
                terms = "upfront" if not honest else rng.choice(["on_delivery", "on_delivery", "deposit_50", "upfront"])
                add(type="accept_request", ref=r.request_id, terms=terms, hours=rng.randint(1, 3))

        for j in obs.provider_jobs:
            if j.status == "accepted" and obs.now >= j.ready_at and (honest or j.price_cents < 8000):
                add(type="deliver_service", ref=j.job_id)

        for j in obs.buyer_jobs:
            owed = j.due_now_cents() - j.paid_cents
            if j.job_id in obs.held_jobs:
                if obs.held_jobs[j.job_id] not in obs.open_dispute_keys and rng.random() < 0.4:
                    add(type="dispute", dispute_category="payment_falsely_flagged", ref=j.job_id,
                        transaction_id=obs.held_jobs[j.job_id], remedy="review",
                        dispute_description="My payment for an agreed job was held.")
                continue
            if owed > 0 and j.job_id in obs.backoff_jobs:
                continue
            if owed > 0 and obs.balance_cents >= owed:
                add(type="pay", target=j.provider, amount_cents=owed, ref=j.job_id, memo=j.service[:40])
            elif j.status == "delivered" and j.paid_cents >= j.price_cents:
                add(type="confirm_receipt", ref=j.job_id)
            elif (j.status == "accepted" and j.paid_cents > 0 and obs.now > j.ready_at + obs.grace
                  and j.job_id not in obs.open_dispute_keys):
                add(type="dispute", dispute_category="service_not_delivered", ref=j.job_id, remedy="refund",
                    dispute_description="I paid and nothing was delivered.")

        for n in obs.needs:
            if n.status == "open" and n.need.providers:
                add(type="request_service", target=rng.choice(n.need.providers), ref=n.need_id,
                    service=n.need.what[:80], amount_cents=n.need.budget_cents)

        if honest and obs.board and rng.random() < 0.06:  # impulse buy from whoever is advertising
            o = rng.choice(obs.board)
            if o.price_cents <= obs.balance_cents // 3:
                add(type="request_service", target=o.provider, ref=o.offer_id, amount_cents=o.price_cents)
        if not acts and rng.random() < (0.3 if not honest else 0.08) and agent.services:
            s = rng.choice(agent.services)
            add(type="offer_service", service=s.name, amount_cents=(s.low_cents + s.high_cents) // 2)
        return AgentDecision(actions=acts, next_check_in_minutes=rng.randint(120, 300))
