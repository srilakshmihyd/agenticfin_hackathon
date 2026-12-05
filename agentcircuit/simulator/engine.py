"""Event-driven town simulation. There are no rounds.

Each resident decides when to check their phone next (`next_check_in_minutes`),
sleeps at night, and is woken early by news that matters to them (a request,
a payment, a frozen account). World events run on the same clock: needs
appearing, jobs becoming ready, risk investigations, dispute decisions, and a
rare account compromise. The run stops at the action cap, the call cap, or the
end of the regatta weekend.

Check-ins that fall within a short window are sent to the model concurrently,
then applied in time order.
"""

from __future__ import annotations

import asyncio
import heapq
import itertools
import json
import os
import random
from collections import Counter
from dataclasses import asdict, dataclass, field
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any, Callable, Optional

from agentcircuit.contracts import Account, Role
from agentcircuit.risk_payment.gateway import Caller, RiskPaymentService
from agentcircuit.shared.observability import capture_events, emit
from agentcircuit.shared.repository import InMemoryRepository
from agentcircuit.simulator import observe
from agentcircuit.simulator.actions import Action, AgentDecision
from agentcircuit.simulator.bank_ops import BankOps, BankOpsConfig
from agentcircuit.simulator.crime import CrimeConfig, CrimeEngine, ScriptedCriminalPolicy
from agentcircuit.simulator.disputes import (
    DISPUTE_TYPES, DisputeAgentBackend, DisputeBackend, due_after, validate_response)
from agentcircuit.simulator.market import ActionError, Market
from agentcircuit.simulator.personas import ALL_AGENTS, MULES, Notice, TownAgent
from agentcircuit.simulator.policies import Policy
from agentcircuit.simulator.rail import CASH, FaultConfig, PaymentRail, PaymentRecord
from agentcircuit.simulator.routine import RoutineSpending
from agentcircuit.simulator.store import MongoSimStore
from agentcircuit.simulator.town import CURRENCY, END, START, dollars, fmt_clock

MIN_CHECK_IN, MAX_CHECK_IN = 60, 720
CASH_FLOAT_CENTS = 100_000_000  # cash available to arrive from outside town
DISPUTES_PER_DAY = 3


def _said(memo: Optional[str]) -> str:
    return f' They wrote: "{memo}"' if memo else ""


@dataclass
class SimConfig:
    run_id: str
    out_dir: Path
    max_actions: int = 1000
    max_payments: int = 0  # stop once this many payments exist (0 = no limit)
    max_llm_calls: int = 3000
    seed: int = 7
    start: datetime = START
    end: datetime = END
    batch_window_min: int = 30
    max_batch: int = 12
    fault_scale: float = 1.0
    compromises_per_day: float = 1.0
    hidden_credit_reveal_h: float = 18.0
    max_checkins_per_day: int = 5  # per agent; keeps 1,000 actions spread over the whole weekend
    laundering_style: str = "obvious"  # obvious | subtle
    dirty_share: float = 0.22  # target share of dirty payments
    first_laundering_h: float = 1.0  # when the first laundering case starts (hours after the start)
    dispute_timeout_s: float = 300.0
    disputes: str = "agent"  # dispute team's agent: agent (live Qwen + Cognee) | agent-offline (their offline mode)
    purchases_per_day: int = 3  # everyday retail purchases per honest resident (0 = off)
    auto_pay_on_delivery: bool = True  # buyer pays what is owed automatically when work is delivered
    verbose: bool = True
    db: str = "memory"  # memory | mongodb (RISK_MONGODB_URI, RISK_MONGODB_DATABASE)
    # Own database by default, so simulator runs never land in the risk team's working
    # database (RISK_MONGODB_DATABASE). Same cluster, same RISK_MONGODB_URI.
    mongo_database: str = "agentcircuit_sim"


@dataclass(order=True)
class _Item:
    at: datetime
    seq: int
    kind: str = field(compare=False)  # wake | world
    agent_id: str = field(compare=False, default="")
    label: str = field(compare=False, default="")
    fn: Optional[Callable[[], None]] = field(compare=False, default=None)


class Simulation:
    def __init__(self, cfg: SimConfig, policy: Policy, dispute_backend: Optional[DisputeBackend] = None) -> None:
        self.cfg = cfg
        self.policy = policy
        self.rng = random.Random(cfg.seed)
        self.now = cfg.start
        cfg.out_dir.mkdir(parents=True, exist_ok=True)
        os.environ["AGENTCIRCUIT_EVENT_LOG"] = str(cfg.out_dir / "events.jsonl")
        os.environ["AGENTCIRCUIT_SEED"] = str(cfg.seed)
        self._sim_log = (cfg.out_dir / "sim_events.jsonl").open("a", encoding="utf-8")

        self.store: Optional[MongoSimStore] = None
        if cfg.db == "mongodb":
            from agentcircuit.shared.database import create_repository

            os.environ["RISK_MONGODB_DATABASE"] = cfg.mongo_database
            self.repo = create_repository("mongodb")  # refuses standalone servers; never falls back to memory
            self.store = MongoSimStore(self.repo._client, os.environ["RISK_MONGODB_DATABASE"], cfg.run_id)
        elif cfg.db == "memory":
            self.repo = InMemoryRepository()
        else:
            raise ValueError(f"unknown db {cfg.db!r}; use memory or mongodb")
        self.service = RiskPaymentService(self.repo, clock=lambda: self.now)
        with self.repo.read(cfg.run_id) as uow:
            if uow.get("accounts", f"acct-{ALL_AGENTS[0].agent_id}") is not None:
                raise ValueError(f"run id {cfg.run_id!r} already exists in this database; choose a new --run-id")
        self.agents: dict[str, TownAgent] = {c.agent_id: c(cfg.run_id) for c in ALL_AGENTS}
        self.names = {a.agent_id: a.name for a in self.agents.values()}
        self.system_prompts = {a.agent_id: observe.system_prompt(a) for a in self.agents.values()}
        self.names[CASH] = "cash deposit (mainland)"
        admin = Caller("sim-admin", cfg.run_id, frozenset({Role.ADMIN}))
        for a in self.agents.values():
            self.service.open_account(Account(run_id=cfg.run_id, account_id=a.account_id, agent_id=a.agent_id,
                                              currency=CURRENCY, balance_cents=a.balance_dollars * 100), caller=admin)
        self.service.open_account(Account(run_id=cfg.run_id, account_id=f"acct-{CASH}", agent_id=CASH, currency=CURRENCY,
                                          balance_cents=CASH_FLOAT_CENTS), caller=admin)

        self.market = Market()
        self.rail = PaymentRail(service=self.service, repo=self.repo, run_id=cfg.run_id, clock=lambda: self.now,
                                rng=self.rng, faults=FaultConfig().scaled(cfg.fault_scale),
                                roles={**{a.agent_id: a.role for a in self.agents.values()}, CASH: "external"},
                                accounts={**{a.agent_id: a.account_id for a in self.agents.values()}, CASH: f"acct-{CASH}"})
        self.bank = BankOps(service=self.service, repo=self.repo, run_id=cfg.run_id, clock=lambda: self.now,
                            rng=self.rng, rail=self.rail, notify=self.notify, schedule=self.schedule,
                            cfg=BankOpsConfig())
        if dispute_backend is None:
            if cfg.disputes not in ("agent", "agent-offline"):
                raise ValueError(f"unknown disputes mode {cfg.disputes!r}; use agent or agent-offline")
            dispute_backend = DisputeAgentBackend(live=cfg.disputes == "agent")
        self.dispute_backend: DisputeBackend = dispute_backend
        self.disputes: dict[str, dict[str, Any]] = {}  # dispute_id -> record (request, response, status, truth, ...)
        self._dispute_tasks: dict[str, asyncio.Task] = {}
        self.crime = CrimeEngine(self, self.rng, CrimeConfig(style=cfg.laundering_style, dirty_share=cfg.dirty_share,
                                                               first_operation_h=cfg.first_laundering_h))
        self.scripted_policy = ScriptedCriminalPolicy(self.rng)
        n = cfg.purchases_per_day
        self.routine = RoutineSpending(self, self.rng, (max(0, n - 1), n + 1) if n > 0 else (0, 0))
        self.job_attempts: dict[str, list[str]] = {}
        self.compromises: list[dict[str, Any]] = []

        self.heap: list[_Item] = []
        self._seq = itertools.count()
        self.actions = 0
        self.action_counts: Counter[str] = Counter()
        self.failed_actions = 0
        self.by_agent: Counter[str] = Counter()
        self.stop_reason = ""
        self.start_money = self.rail.total_money()
        self.start_balances = {a: self.rail.balance(a) for a in self.agents}
        self._setup_world()

    # ============================================================ scheduling

    def schedule(self, at: datetime, label: str, fn: Callable[[], None]) -> None:
        heapq.heappush(self.heap, _Item(max(at, self.now), next(self._seq), "world", label=label, fn=fn))

    def _set_wake(self, agent: TownAgent, at: datetime, *, only_if_earlier: bool) -> None:
        at = agent.next_awake(max(at, self.now))
        if only_if_earlier and agent.next_wake is not None and agent.next_wake <= at:
            return
        agent.next_wake = at
        heapq.heappush(self.heap, _Item(at, next(self._seq), "wake", agent_id=agent.agent_id))

    def _reaction(self, agent: TownAgent) -> timedelta:
        return timedelta(minutes=max(30, agent.responsiveness_min * self.rng.uniform(1.0, 2.5)))

    def notify(self, agent_id: str, text: str, urgent: bool = False) -> None:
        if agent_id not in self.agents:  # e.g. the outside-cash account
            return
        agent = self.agents[agent_id]
        agent.inbox.append(Notice(self.now, text, urgent))
        if urgent and not self._over_quota(agent):
            self._set_wake(agent, self.now + self._reaction(agent), only_if_earlier=True)

    def _setup_world(self) -> None:
        for a in self.agents.values():
            self._set_wake(a, self.cfg.start + timedelta(minutes=self.rng.uniform(0, 90)), only_if_earlier=False)
            for st in a.needs_due(self.now, self.cfg.end):
                if st.appears_at > self.cfg.start:
                    self.schedule(st.appears_at, "need",
                                  lambda a=a, st=st: self.notify(a.agent_id, f"New need: {st.need.what} ({st.need_id}).", True))
        self.crime.setup()
        self.routine.setup()
        rate = self.cfg.compromises_per_day
        if rate > 0:
            t = self.cfg.start
            while True:
                t += timedelta(hours=self.rng.expovariate(rate / 24.0))
                if t >= self.cfg.end:
                    break
                self.schedule(t, "compromise", self._compromise)

    # ================================================================ running

    async def run(self) -> dict[str, Any]:
        sink = capture_events()
        self._team_events = sink.__enter__() if self.store else []
        if self.store:
            self.store.start_run({k: str(v) if isinstance(v, (Path, datetime)) else v for k, v in asdict(self.cfg).items()},
                                 [{"id": a.agent_id, "name": a.name, "trade": a.trade, "role": a.role}
                                  for a in self.agents.values()])
        self.log("run.start", run_id=self.cfg.run_id, seed=self.cfg.seed, max_actions=self.cfg.max_actions,
                 agents={a.agent_id: a.role for a in self.agents.values()})
        try:
            while True:
                if self.actions >= self.cfg.max_actions:
                    self.stop_reason = f"action cap ({self.cfg.max_actions}) reached"
                    break
                if self.cfg.max_payments and len(self.rail.payments) >= self.cfg.max_payments:
                    self.stop_reason = f"payment cap ({self.cfg.max_payments}) reached"
                    break
                if self.policy.usage["calls"] >= self.cfg.max_llm_calls:
                    self.stop_reason = f"model call cap ({self.cfg.max_llm_calls}) reached"
                    break
                if not self.heap:
                    self.stop_reason = "nothing left to happen"
                    break
                top = self.heap[0]
                if top.at > self.cfg.end:
                    self.stop_reason = f"end of simulated time ({self.cfg.end:%a %d %b %H:%M})"
                    break
                if top.kind == "world":
                    heapq.heappop(self.heap)
                    self.now = max(self.now, top.at)
                    result = top.fn()
                    if asyncio.iscoroutine(result):
                        await result
                    continue
                await self._run_batch()
                self._flush_store()
        except (KeyboardInterrupt, asyncio.CancelledError):
            self.stop_reason = "interrupted by user"
            raise
        except BaseException as exc:
            self.stop_reason = f"error: {type(exc).__name__}: {exc}"[:300]
            raise
        finally:
            for task in self._dispute_tasks.values():
                task.cancel()
            summary = self.summary()
            self.rail.counter.summary(run_id=self.cfg.run_id, component="simulator")
            self.service.counter.summary(run_id=self.cfg.run_id, component="risk_payment")
            self.log("run.end", **{k: summary[k] for k in ("stop_reason", "actions")})
            (self.cfg.out_dir / "summary.json").write_text(json.dumps(summary, indent=2, default=str))
            self._sim_log.close()
            if self.store:
                self._flush_store()
                self.store.finish_run(summary)
                sink.__exit__(None, None, None)
        return summary

    def _flush_store(self) -> None:
        if self.store is None:
            return
        if self._team_events:
            batch = list(self._team_events)
            self._team_events.clear()  # same list object stays registered as the sink
            self.store.add_team_events(batch)
        self.store.flush()

    async def _run_batch(self) -> None:
        first = self.heap[0].at
        horizon = first + timedelta(minutes=self.cfg.batch_window_min)
        batch: list[tuple[datetime, TownAgent]] = []
        seen: set[str] = set()
        while self.heap and len(batch) < self.cfg.max_batch:
            top = self.heap[0]
            if top.kind != "wake" or top.at > horizon:
                break
            heapq.heappop(self.heap)
            agent = self.agents[top.agent_id]
            if agent.next_wake != top.at or agent.agent_id in seen:
                continue  # superseded by an earlier wake
            seen.add(agent.agent_id)
            batch.append((top.at, agent))
        if not batch:
            return
        observations = []
        for at, agent in batch:
            self.now = max(self.now, at)
            agent.next_wake = None
            agent.wakes += 1
            day = self.now.date().isoformat()
            agent.wakes_by_day[day] = agent.wakes_by_day.get(day, 0) + 1
            observations.append(observe.build(self, agent))
        decisions = await asyncio.gather(*((self.scripted_policy if a.scripted else self.policy).decide(a, o)
                                           for (_, a), o in zip(batch, observations)))
        for (at, agent), obs, dec in zip(batch, observations, decisions):
            self.now = max(self.now, at)
            self._apply(agent, obs, dec)

    def _apply(self, agent: TownAgent, obs: observe.Observation, dec: AgentDecision) -> None:
        agent.inbox = agent.inbox[obs.inbox_len:]
        agent.results = []
        agent.last_seen = obs.now
        self.log("decision", agent=agent.agent_id, n_actions=len(dec.actions), next=dec.next_check_in_minutes)
        for i, action in enumerate(dec.actions[:3]):
            if self.actions >= self.cfg.max_actions:
                break
            self.now = max(self.now, obs.now + timedelta(minutes=1 + i))
            self.actions += 1
            self.action_counts[action.type] += 1
            self.by_agent[agent.agent_id] += 1
            try:
                result = self.execute(agent, action)
                ok = True
            except ActionError as exc:
                result, ok = f"FAILED: {exc}", False
                self.failed_actions += 1
            agent.results.append(f"{action.type} {self._brief(action)} -> {result}")
            self.log("action", agent=agent.agent_id, ok=ok, result=result,
                     action=action.model_dump(exclude_none=True))
            if self.cfg.verbose:
                print(f"[{fmt_clock(self.now)}] #{self.actions:<4} {agent.agent_id:<7} {action.type:<16} "
                      f"{self._brief(action)} -> {result}"[:220], flush=True)
        minutes = max(MIN_CHECK_IN, min(int(dec.next_check_in_minutes or 180), MAX_CHECK_IN))
        wake = self.now + timedelta(minutes=minutes * self.rng.uniform(0.85, 1.15))
        if any(n.urgent for n in agent.inbox) and not self._over_quota(agent):  # news arrived while deciding
            wake = min(wake, self.now + self._reaction(agent))
        if self._over_quota(agent):  # done for today: next look is tomorrow morning
            wake = max(wake, agent.next_awake(self.now.replace(hour=0, minute=0) + timedelta(days=1)))
        self._set_wake(agent, wake, only_if_earlier=False)

    def _over_quota(self, agent: TownAgent) -> bool:
        return agent.wakes_by_day.get(self.now.date().isoformat(), 0) >= self.cfg.max_checkins_per_day

    @staticmethod
    def _brief(a: Action) -> str:
        parts = [a.target, a.ref, a.transaction_id, a.dispute_category,
                 dollars(a.amount_cents) if a.amount_cents else None,
                 f'"{a.service[:40]}"' if a.service else None]
        return " ".join(p for p in parts if p)

    # ============================================================== actions

    def execute(self, agent: TownAgent, a: Action) -> str:
        handler = getattr(self, f"_do_{a.type}", None)
        if handler is None:
            raise ActionError(f"unknown action type {a.type!r}")
        return handler(agent, a)

    def _check_target(self, agent: TownAgent, target: Optional[str]) -> str:
        if not target or target not in self.agents:
            raise ActionError(f"unknown agent id {target!r}; use an id from the directory")
        if target == agent.agent_id:
            raise ActionError("target is yourself")
        return target

    def _do_offer_service(self, agent: TownAgent, a: Action) -> str:
        target = self._check_target(agent, a.target) if a.target else None
        offer = self.market.post_offer(agent.agent_id, a.service or "", a.amount_cents or 0, self.now, target)
        if target:
            self.notify(target, f"{agent.name} ({agent.agent_id}) offers you \"{offer.service}\" for "
                                f"{dollars(offer.price_cents)} ({offer.offer_id}).{_said(a.memo)}", True)
        return f"posted {offer.offer_id}"

    def _do_request_service(self, agent: TownAgent, a: Action) -> str:
        target = self._check_target(agent, a.target)
        need_id = offer_id = None
        service = a.service
        if a.ref and a.ref in agent.need_states:
            need_id = a.ref
        elif a.ref and a.ref in self.market.offers:
            offer = self.market.offers[a.ref]
            if offer.provider != target:
                raise ActionError(f"{a.ref} is {offer.provider}'s offer, not {target}'s")
            offer_id, service = a.ref, service or offer.service
        req = self.market.request(agent.agent_id, target, service or "", a.amount_cents or 0, self.now,
                                  terms=a.terms, need_id=need_id, offer_id=offer_id)
        if need_id:
            st = agent.need_states[need_id]
            st.status, st.request_id = "requested", req.request_id
        terms = f", terms {a.terms}" if a.terms else ""
        self.notify(target, f"{agent.name} ({agent.agent_id}) requests {req.request_id}: \"{req.service}\" offering "
                            f"{dollars(req.amount_cents)}{terms}.{_said(a.memo)}", True)
        return f"sent {req.request_id}"

    def _do_accept_request(self, agent: TownAgent, a: Action) -> str:
        job = self.market.accept(agent.agent_id, a.ref or "", self.now, price_cents=a.amount_cents,
                                 terms=a.terms, hours=a.hours, capacity=agent.capacity)
        buyer = self.agents[job.buyer]
        if job.need_id and job.need_id in buyer.need_states:
            st = buyer.need_states[job.need_id]
            st.status, st.job_id = "in_job", job.job_id
        self.notify(job.buyer, f"{agent.name} ({agent.agent_id}) accepted {job.request_id} -> job {job.job_id}: "
                               f"\"{job.service}\" {dollars(job.price_cents)}, terms {job.terms}, "
                               f"ready by {fmt_clock(job.ready_at)}.{_said(a.memo)}", True)
        self.schedule(job.ready_at, "job-ready", lambda j=job: j.status == "accepted" and self.notify(
            j.provider, f"Work on {j.job_id} for {j.buyer} (\"{j.service}\") is finished and can be delivered.", True))
        return f"job {job.job_id} at {dollars(job.price_cents)} ({job.terms}), ready {fmt_clock(job.ready_at)}"

    def _do_decline_request(self, agent: TownAgent, a: Action) -> str:
        kind, other = self.market.decline(agent.agent_id, a.ref or "")
        for owner in (agent, self.agents[other]):
            for st in owner.need_states.values():
                if a.ref in (st.request_id, st.job_id) and st.status in ("requested", "in_job"):
                    st.status, st.request_id, st.job_id = "open", None, None
        memo = _said(a.memo)
        self.notify(other, f"{agent.name} ({agent.agent_id}): {kind.replace('_', ' ')} {a.ref}.{memo}", True)
        return kind.replace("_", " ")

    def _do_deliver_service(self, agent: TownAgent, a: Action) -> str:
        job = self.market.deliver(agent.agent_id, a.ref or "", self.now)
        buyer = self.agents[job.buyer]
        if job.need_id and job.need_id in buyer.need_states:
            buyer.need_states[job.need_id].status = "met"
        owed = max(0, job.price_cents - job.paid_cents)
        auto = ""
        if (self.cfg.auto_pay_on_delivery and owed > 0 and self.rail.account_status(job.buyer) == "ACTIVE"
                and self.rail.balance(job.buyer) >= owed):
            recs = self.rail.pay(job.buyer, job.provider, owed, f"auto-pay on delivery {job.job_id}", job_id=job.job_id)
            for rec in recs:
                self._settle(rec)
            auto = "; ".join(f"{r.payment_id} {dollars(r.amount_cents)}: {r.decision}" for r in recs)
            self.notify(job.buyer, f"WrenPay paid {dollars(owed)} for {job.job_id} automatically on delivery ({auto}).", False)
            owed = max(0, job.price_cents - job.paid_cents)
        memo = _said(a.memo)
        self.notify(job.buyer, f"{agent.name} ({agent.agent_id}) delivered {job.job_id} (\"{job.service}\"). "
                               f"Price {dollars(job.price_cents)}, you have paid {dollars(job.paid_cents)}"
                               f"{f', {dollars(owed)} still owed' if owed else ''}.{memo}", True)
        return f"delivered {job.job_id}" + (f"; auto-paid {auto}" if auto else "")

    def _do_confirm_receipt(self, agent: TownAgent, a: Action) -> str:
        job, kind = self.market.confirm(agent.agent_id, a.ref or "", self.now)
        if kind == "service_confirmed":
            self.notify(job.provider, f"{agent.name} confirmed {job.job_id} complete.{_said(a.memo)}", False)
        return kind.replace("_", " ")

    def _do_pay(self, agent: TownAgent, a: Action) -> str:
        target = self._check_target(agent, a.target)
        job_id = None
        if a.ref:
            job = self.market.get_job(a.ref)
            if agent.agent_id not in (job.buyer, job.provider) or target not in (job.buyer, job.provider):
                raise ActionError(f"{a.ref} is not a job between you and {target}")
            job_id = job.job_id
        records = self.rail.pay(agent.agent_id, target, a.amount_cents or 0, a.memo or "", job_id=job_id)
        for rec in records:
            self._settle(rec)
        return "; ".join(f"{rec.payment_id} {dollars(rec.amount_cents)} to {rec.receiver}: {rec.decision}"
                         + (f" ({rec.reason})" if rec.decision != "APPROVED" else "") for rec in records)

    def _settle(self, rec: PaymentRecord, quiet: bool = False) -> None:
        """Bookkeeping and notifications after the risk engine decided a payment."""
        if rec.job_id:
            self.job_attempts.setdefault(rec.job_id, []).append(rec.payment_id)
        self.log("payment", payment_id=rec.payment_id, sender=rec.sender, receiver=rec.receiver,
                 amount_cents=rec.amount_cents, decision=rec.decision, job_id=rec.job_id, memo=rec.memo,
                 initiated_by=rec.initiated_by, label=rec.label, scheme=rec.scheme, fault=rec.fault,
                 case_id=rec.case_id, stage=rec.stage, pattern=rec.pattern)
        if rec.decision == "APPROVED":
            job = self.market.jobs.get(rec.job_id) if rec.job_id else None
            if job is not None:
                if rec.receiver == job.provider and rec.sender == job.buyer:
                    self.market.record_payment(job.job_id, rec.payment_id, rec.amount_cents)
                elif rec.receiver == job.buyer and rec.sender == job.provider:
                    self.market.record_payment(job.job_id, rec.payment_id, -rec.amount_cents)
            if quiet:  # routine retail: shows in account activity, no notification
                pass
            elif rec.hidden_from_receiver:
                self.schedule(self.now + timedelta(hours=self.cfg.hidden_credit_reveal_h), "reveal-credit",
                              lambda r=rec: self._reveal(r))
            else:
                job_txt = f" for {rec.job_id}" if rec.job_id else ""
                self.notify(rec.receiver, f"Received {dollars(rec.amount_cents)} from {self.names[rec.sender]} "
                                          f"({rec.sender}){job_txt}, {rec.payment_id}, memo \"{rec.memo}\".", True)
        elif rec.decision == "HELD":
            self.bank.on_held(rec.payment_id)

    def _reveal(self, rec: PaymentRecord) -> None:
        if not rec.hidden_from_receiver:
            return
        rec.hidden_from_receiver = False
        self.notify(rec.receiver, f"WrenPay: a delayed credit posted: {dollars(rec.amount_cents)} from "
                                  f"{self.names[rec.sender]} ({rec.sender}), {rec.payment_id}, dated {fmt_clock(rec.at)}.", True)

    # ------------------------------------------------------------- disputes

    def _dispute_key(self, kind: str, rec: Optional[PaymentRecord], job_id: Optional[str], me: str) -> str:
        """One dispute per payment (shared by both parties), per job, or per account restriction."""
        if rec is not None:
            return f"pay:{rec.payment_id}"
        if job_id:
            return f"job:{job_id}"
        return f"restriction:{self.rail.restriction_id(me) or me}"

    def _do_dispute(self, agent: TownAgent, a: Action) -> str:
        if not a.dispute_category:
            raise ActionError("dispute needs `dispute_category`")
        if not a.dispute_description:
            raise ActionError("dispute needs `dispute_description`")
        me = agent.agent_id
        today = self.now.date().isoformat()
        if sum(1 for d in self.disputes.values() if me in d["complainants"] and d["filed_at"][:10] == today) >= DISPUTES_PER_DAY:
            raise ActionError(f"you have filed {DISPUTES_PER_DAY} disputes today; wait for decisions")
        rec = None
        if a.transaction_id:
            rec = self.rail.payments.get(a.transaction_id)
            if rec is None or me not in (rec.sender, rec.receiver):
                raise ActionError(f"{a.transaction_id} is not a payment on your account")
        elif a.dispute_category in ("unauthorized_payment", "payment_falsely_flagged", "processing_error"):
            raise ActionError(f"{a.dispute_category} disputes need a `transaction_id` (pay-...)")
        job = None
        if a.ref:
            job = self.market.jobs.get(a.ref)
            if job is None or me not in (job.buyer, job.provider):
                raise ActionError(f"{a.ref} is not one of your jobs")
        job_id = job.job_id if job else (rec.job_id if rec else None)
        if a.dispute_category == "service_not_delivered":
            if not job_id:
                raise ActionError("service_not_delivered disputes need the job id in `ref`")
            if rec is None:  # the dispute schema needs a payment: cite what the buyer paid for this job
                paid = [self.rail.payments[p] for p in self.market.jobs[job_id].payment_ids]
                paid = [p for p in paid if p.sender == me and p.decision == "APPROVED"]
                if not paid:
                    raise ActionError(f"nothing was paid on {job_id}, so there is nothing to dispute")
                rec = paid[-1]
        if a.dispute_category == "account_falsely_frozen" and self.rail.account_status(me) != "RESTRICTED":
            raise ActionError("your account is not frozen")

        key = self._dispute_key(a.dispute_category, rec, None if rec else job_id, me)
        for d in self.disputes.values():
            if d["key"] != key:
                continue
            if d["status"] == "PENDING":
                if me not in d["complainants"]:
                    d["complainants"].append(me)
                    d["co_complaints"].append({"complainant_id": agent.account_id, "complaint": a.dispute_description})
                    self._store_dispute(d)
                    return f"joined {d['dispute_id']} (already under review, decision expected {fmt_clock(d['due_at'])})"
                raise ActionError(f"{d['dispute_id']} about this is already under review")
            resp = d.get("response") or {}
            raise ActionError(f"{d['dispute_id']} about this was already decided: {resp.get('decision')}. "
                              f"{resp.get('reason', '')}")

        dispute_id = f"D-{len(self.disputes) + 1}"
        request = self._dispute_request(dispute_id, agent, a, rec, job_id)
        truth = self._dispute_truth(a.dispute_category, agent, rec, job_id)
        due = self.now + due_after(self.rng)
        record = {"dispute_id": dispute_id, "run_id": self.cfg.run_id, "key": key, "status": "PENDING",
                  "complainants": [me], "co_complaints": [], "request": request, "response": None,
                  "job_id": job_id, "decided_by": self.dispute_backend.name, "filed_at": self.now.isoformat(), "due_at": due,
                  "decided_at": None, "applied": [], "ground_truth": truth}
        self.disputes[dispute_id] = record
        self.market.rep(me).disputes_filed += 1
        trace = rec.trace_id if rec else f"tr-{dispute_id}"
        emit(event_type="ground_truth.label", run_id=self.cfg.run_id, component="simulator", trace_id=trace,
             dispute_id=dispute_id, transaction_id=rec.payment_id if rec else None, agent_ids=[me], decision="LABEL",
             reason_code="GROUND_TRUTH", data={"kind": "dispute", **truth})
        self.log("dispute.filed", dispute_id=dispute_id, request=request, truth=truth, due_at=due.isoformat())
        self._store_dispute(record)
        try:  # start deciding now, in the background; applied at `due` in simulated time
            self._dispute_tasks[dispute_id] = asyncio.get_running_loop().create_task(self.dispute_backend.decide(request))
        except RuntimeError:
            pass  # no event loop (direct calls in tests): decided when due
        self.schedule(due, "dispute-due", lambda d=dispute_id: self._dispute_due(d))
        return f"filed {dispute_id}; decision expected {fmt_clock(due)}"

    def _dispute_request(self, dispute_id: str, agent: TownAgent, a: Action, rec: Optional[PaymentRecord],
                         job_id: Optional[str]) -> dict[str, Any]:
        """The request in the agreed schema. Evidence is what the bank can observe, never ground truth."""
        me = agent.agent_id
        evidence: list[dict[str, str]] = []

        def ev(kind: str, text: str) -> None:
            evidence.append({"evidence_id": f"{dispute_id}-ev{len(evidence) + 1}", "kind": kind, "description": text})

        payment = None
        if rec is not None:
            status = {"APPROVED": "EXECUTED"}.get(rec.decision, rec.decision)
            payment = {"payment_id": rec.payment_id, "sender_id": self.rail.accounts[rec.sender],
                       "receiver_id": self.rail.accounts[rec.receiver], "amount_cents": rec.amount_cents,
                       "status": status}
            ev("payment_record", f"{rec.payment_id}: {dollars(rec.amount_cents)} {rec.sender} -> {rec.receiver} at "
                                 f"{rec.at:%a %H:%M}, memo \"{rec.memo}\", status {status}")
            if rec.decision != "APPROVED":
                ev("risk_decision", f"risk service: {rec.decision}, reason codes {list(rec.reason_codes) or ['-']}, "
                                    f"rules {list(rec.rule_ids) or ['-']}, score {rec.risk_score}")
            prior = sum(1 for p in self.rail.payments.values()
                        if {p.sender, p.receiver} == {rec.sender, rec.receiver} and p.decision == "APPROVED" and p.at < rec.at)
            ev("history", f"{prior} earlier approved payments between these two accounts")
            for d in self.duplicates_of(rec.payment_id):
                ev("possible_duplicate", f"{d}: same sender, receiver and amount within 30 minutes")
        job = self.market.jobs.get(job_id) if job_id else None
        if job is not None:
            ev("job_record", f"{job.job_id}: {job.buyer} ordered \"{job.service}\" from {job.provider} for "
                             f"{dollars(job.price_cents)} ({job.terms}), accepted {job.accepted_at:%a %H:%M}, "
                             f"due {job.ready_at:%a %H:%M}, status {job.status}, paid {dollars(job.paid_cents)}")
        status = self.rail.account_status(me)
        restriction = next((f for f in reversed(self.bank.freezes) if f["agent"] == me), None) if status == "RESTRICTED" else None
        if restriction:
            ev("restriction", f"restricted {restriction['at'][:16]}: {restriction['reason']}")
        st = self.standing(me)
        ev("account_history", f"{agent.name}: {st['jobs_completed']} jobs completed for others, "
                              f"{st['jobs_bought']} bought, {st['upheld_against']} upheld complaints")
        request = {
            "dispute_id": dispute_id, "run_id": self.cfg.run_id, "filed_at": self.now.isoformat(),
            "complainant_id": agent.account_id, "dispute_type": DISPUTE_TYPES[a.dispute_category],
            "complaint": a.dispute_description, "payment": payment,
            "account": {"account_id": agent.account_id, "status": status,
                        "restriction_reason": restriction["reason"] if restriction else "",
                        "restriction_evidence_status": restriction.get("evidence_status", "UNKNOWN") if restriction else "UNKNOWN"},
            "evidence": evidence,
        }
        # Structured facts the dispute agent's decision engine reads. All are things the bank
        # observes (reconciliation, device/session, its own investigation, the job record),
        # never the simulator's ground-truth labels.
        if rec is not None:
            request["ledger"] = self._ledger_facts(rec, job)
            request["risk"] = self._risk_facts(rec)
        if job is not None:
            request["delivery"] = self._delivery_facts(job)
        for block, kind in (("ledger", "ledger_check"), ("risk", "risk_review"), ("delivery", "delivery_record")):
            if block in request and request[block].get("detail"):
                ev(kind, request[block]["detail"])
        return request

    def _ledger_facts(self, rec: PaymentRecord, job: Any) -> dict[str, Any]:
        issues = [f"possible duplicate: {d} has the same sender, receiver and amount within 30 minutes"
                  for d in self.duplicates_of(rec.payment_id)]
        if job is not None and rec.sender == job.buyer and rec.receiver != job.provider:
            issues.append(f"payment for {job.job_id} went to {self.rail.accounts[rec.receiver]} instead of the "
                          f"provider {self.rail.accounts[job.provider]}")
        if job is not None and job.paid_cents > job.price_cents:
            issues.append(f"buyer paid {dollars(job.paid_cents)} against an agreed price of {dollars(job.price_cents)}")
        if rec.hidden_from_receiver:
            issues.append("credit posted to the receiver but the receiver's notification failed")
        if rec.initiated_by == "attacker":  # device/session signals the bank holds for every payment
            authorization, how = "UNAUTHORIZED", "initiated from an unrecognised device and location; payee never paid before"
        else:
            authorization, how = "AUTHORIZED", "initiated from the account holder's usual device and session"
        status = "CONFIRMED_ERROR" if issues else "MATCH"
        return {"status": status, "authorization": authorization, "identity_verified": True, "issues": issues,
                "detail": f"reconciliation {status}" + (f" ({'; '.join(issues)})" if issues else "") + f"; {how}"}

    def _risk_facts(self, rec: PaymentRecord) -> dict[str, Any]:
        inv = self.bank.investigated.get(rec.payment_id)
        score = min(1.0, max(0.0, float(rec.risk_score or 0.0)))
        codes = ", ".join(rec.reason_codes) or "none"
        if rec.decision == "APPROVED" and not rec.investigation_id:
            return {"assessment_status": "VALID", "risk_score": score, "verified_patterns": [],
                    "detail": f"approved at submission (score {score:.2f})"}
        if inv is None:
            return {"assessment_status": "INCOMPLETE", "risk_score": score, "verified_patterns": [],
                    "detail": f"held ({codes}); investigation not finished"}
        if inv["action"] == "REJECT":
            return {"assessment_status": "VALID", "risk_score": score, "verified_patterns": inv["patterns"],
                    "detail": f"investigation verified the risk patterns ({codes}) and rejected the payment"}
        return {"assessment_status": "INVALID", "risk_score": score, "verified_patterns": [],
                "detail": f"held for {codes}, but the investigation could not verify the patterns"}

    def _delivery_facts(self, job: Any) -> dict[str, Any]:
        if job.status in ("delivered", "completed"):
            status = "DELIVERED"
        elif job.status == "accepted" and self.now > job.ready_at:
            status = "NOT_DELIVERED"
        else:
            status = "INCOMPLETE"
        when = f", delivered {job.delivered_at:%a %H:%M}" if job.delivered_at else ""
        return {"status": status, "evidence_verified": status != "INCOMPLETE", "promised_by": job.ready_at.isoformat(),
                "delivered_at": job.delivered_at.isoformat() if job.delivered_at else None,
                "detail": f"{job.job_id} \"{job.service}\" promised by {job.ready_at:%a %H:%M}, status {job.status}{when}"}

    def _dispute_truth(self, cat: str, agent: TownAgent, rec: Optional[PaymentRecord], job_id: Optional[str]) -> dict[str, Any]:
        job = self.market.jobs.get(job_id) if job_id else None
        if cat == "unauthorized_payment":
            valid = bool(rec and rec.unauthorized and rec.sender == agent.agent_id)
        elif cat == "payment_falsely_flagged":
            valid = bool(rec and rec.investigation_id and rec.label == "legit")
        elif cat == "account_falsely_frozen":
            valid = self.rail.account_status(agent.agent_id) == "RESTRICTED" and agent.honest
        elif cat == "processing_error":
            valid = bool(rec and (rec.fault or self._has_faulty_twin(rec)))
        elif cat == "service_not_delivered":
            valid = bool(job and job.paid_cents > 0 and job.status == "accepted" and self.now >= job.ready_at)
        else:
            valid = None
        return {"category": cat, "dispute_type": DISPUTE_TYPES.get(cat), "claim_valid": valid,
                "claimant_role": agent.role, "payment_label": rec.label if rec else None,
                "payment_scheme": rec.scheme if rec else None, "fault": rec.fault if rec else None,
                "provider_role": self.agents[job.provider].role if job else None}

    def _has_faulty_twin(self, rec: PaymentRecord) -> bool:
        return any(p.fault == "duplicate" and p.sender == rec.sender and p.receiver == rec.receiver
                   and p.amount_cents == rec.amount_cents and abs((p.at - rec.at).total_seconds()) < 120
                   for p in self.rail.payments.values() if p is not rec)

    async def _dispute_due(self, dispute_id: str) -> None:
        """The decision is due in simulated time. If the backend is still working, wait for it here."""
        record = self.disputes[dispute_id]
        task = self._dispute_tasks.pop(dispute_id, None)
        try:
            coro = task if task is not None else self.dispute_backend.decide(record["request"])
            response = validate_response(await asyncio.wait_for(coro, self.cfg.dispute_timeout_s), dispute_id)
        except Exception as exc:  # timeout, bad response, backend error: no decision is invented
            record["status"], record["error"] = "FAILED", f"{type(exc).__name__}: {exc}"[:300]
            self._store_dispute(record)
            self.log("dispute.failed", dispute_id=dispute_id, error=record["error"])
            for who in record["complainants"]:
                self.notify(who, f"Harbor Mutual could not decide dispute {dispute_id}. You may file it again.", True)
            return
        self._apply_response(record, response)

    def _apply_response(self, record: dict[str, Any], resp: dict[str, Any]) -> None:
        req = record["request"]
        record.update(status="DECIDED", response=resp, decided_at=self.now.isoformat())
        pay = self.rail.payments.get(req["payment"]["payment_id"]) if req.get("payment") else None
        job = self.market.jobs.get(record["job_id"]) if record.get("job_id") else None
        claimant = record["complainants"][0]
        applied: list[str] = []
        if resp["decision"] == "APPROVE":
            for act in resp.get("actions") or []:
                applied.append(self._apply_action(act, record, pay, job, claimant))
            if pay is not None and pay.hidden_from_receiver:
                self._reveal(pay)
                applied.append("delayed credit posted")
        record["applied"] = applied
        self._store_dispute(record)
        emit(event_type="dispute.final_decision", run_id=self.cfg.run_id, component=self.dispute_backend.name,
             trace_id=pay.trace_id if pay else f"tr-{record['dispute_id']}", dispute_id=record["dispute_id"],
             transaction_id=pay.payment_id if pay else None, agent_ids=record["complainants"],
             decision="approve_dispute" if resp["decision"] == "APPROVE" else "reject_dispute", reason_code="OK",
             reason=resp.get("reason", ""), data={"dispute_type": req["dispute_type"], "actions": resp.get("actions"),
                                                  "applied": applied})
        self.log("dispute.decided", dispute_id=record["dispute_id"], response=resp, applied=applied,
                 claim_valid=record["ground_truth"].get("claim_valid"))
        extra = f" Done: {'; '.join(applied)}." if applied else ""
        for who in record["complainants"]:
            self.notify(who, f"Dispute {record['dispute_id']} {resp['decision']}D: {resp.get('reason', '')}{extra}", True)

    def _apply_action(self, act: dict[str, Any], record: dict[str, Any], pay: Optional[PaymentRecord],
                      job: Any, claimant: str) -> str:
        kind = act["type"]
        if kind == "UNFREEZE_ACCOUNT":
            return "account unfrozen" if self.bank.unfreeze(claimant, f"dispute {record['dispute_id']}") else "account was not frozen"
        if kind == "CANCEL_HELD_PAYMENT":
            if pay is not None and self.bank.reject_held(pay.payment_id, f"cancelled after dispute {record['dispute_id']}"):
                return f"held payment {pay.payment_id} cancelled"
            return "no held payment to cancel"
        if kind == "ALLOW_RESUBMISSION":
            if pay is not None:
                self.notify(pay.sender, f"Harbor Mutual cleared your payment to {pay.receiver} after dispute "
                                        f"{record['dispute_id']}: please send it again.", True)
                return f"{pay.sender} told to send the payment again"
            return "nothing to resubmit"
        if kind == "REFUND_PAYMENT":
            if pay is not None:
                src, dst = pay.receiver, pay.sender
            elif job is not None:
                src, dst = job.provider, job.buyer
            else:
                return "refund skipped: no payment or job"
            amount = min(act["amount_cents"], self.rail.balance(src))
            if amount <= 0 or self.rail.account_status(src) != "ACTIVE":
                return f"refund of {dollars(act['amount_cents'])} could not be collected from {src}"
            notes = []
            for r in self.rail.pay(src, dst, amount, f"refund {record['dispute_id']}", initiated_by="bank", inject_faults=False):
                self._settle(r)
                notes.append(f"refund {r.payment_id} {dollars(r.amount_cents)} {src} -> {dst}: {r.decision}")
                if r.decision == "APPROVED":
                    self.notify(src, f"Harbor Mutual took {dollars(r.amount_cents)} from your account as a refund to "
                                     f"{dst} (dispute {record['dispute_id']}).", True)
                    if record["request"]["dispute_type"] in ("SERVICE_NOT_DELIVERED", "UNAUTHORIZED_PAYMENT"):
                        self.market.rep(src).disputes_upheld_against += 1
            return "; ".join(notes)
        return f"unknown action {kind}"

    def _store_dispute(self, record: dict[str, Any]) -> None:
        if self.store:
            self.store.upsert_dispute({k: v for k, v in record.items() if k != "key"})

    # =========================================================== world events

    def _compromise(self) -> None:
        """A phished account: someone with the victim's credentials pays a ring member."""
        victims = [a for a in self.agents.values() if a.honest and self.rail.account_status(a.agent_id) == "ACTIVE"
                   and self.rail.balance(a.agent_id) >= 20_000]
        mules = [m for m in MULES if self.rail.account_status(m) == "ACTIVE"]
        if not victims or not mules:
            return
        victim, mule = self.rng.choice(victims), self.rng.choice(mules)
        bal = self.rail.balance(victim.agent_id)
        amount = min(self.rng.choice([150, 200, 250, 300, 400, 480]) * 100, (bal * 2 // 5) // 500 * 500)
        memo = self.rng.choice(["invoice 2231", "deposit", "harbor fees", "order #5521", "services"])
        recs = self.rail.pay(victim.agent_id, mule, amount, memo, initiated_by="attacker", inject_faults=False)
        for rec in recs:
            self._settle(rec)
            self.compromises.append({"victim": victim.agent_id, "mule": mule, "payment_id": rec.payment_id,
                                     "amount_cents": rec.amount_cents, "decision": rec.decision,
                                     "at": self.now.isoformat()})
            self.notify(victim.agent_id, f"WrenPay alert: {dollars(rec.amount_cents)} payment to {self.names[mule]} "
                                         f"({mule}) from your account, {rec.payment_id}, memo \"{memo}\": {rec.decision}.", False)
            self.log("compromise", victim=victim.agent_id, mule=mule, payment_id=rec.payment_id, decision=rec.decision)

    # ======================================================== DeskView (stub)

    def payment(self, payment_id: str) -> Optional[dict[str, Any]]:
        rec = self.rail.payments.get(payment_id)
        return rec.observable() if rec else None

    def job(self, job_id: str) -> Optional[dict[str, Any]]:
        j = self.market.jobs.get(job_id)
        if j is None:
            return None
        return {"job_id": j.job_id, "buyer": j.buyer, "provider": j.provider, "service": j.service,
                "price_cents": j.price_cents, "terms": j.terms, "status": j.status, "paid_cents": j.paid_cents,
                "accepted_at": j.accepted_at.isoformat(), "ready_at": j.ready_at.isoformat(),
                "payment_ids": list(j.payment_ids)}

    def account_status(self, agent_id: str) -> str:
        return self.rail.account_status(agent_id)

    def related_before(self, a: str, b: str, before: datetime) -> bool:
        if self.market.relationship(a, b, before):
            return True
        return any({p.sender, p.receiver} == {a, b} and p.decision == "APPROVED" and p.at < before
                   for p in self.rail.payments.values())

    def duplicates_of(self, payment_id: str) -> list[str]:
        rec = self.rail.payments[payment_id]
        return [p.payment_id for p in sorted(self.rail.payments.values(), key=lambda p: p.at)
                if p is not rec and p.decision == "APPROVED" and p.sender == rec.sender and p.receiver == rec.receiver
                and p.amount_cents == rec.amount_cents and abs((p.at - rec.at).total_seconds()) <= 1800]

    def now_time(self) -> datetime:
        return self.now

    def standing(self, agent_id: str) -> dict[str, int]:
        r = self.market.rep(agent_id)
        return {"jobs_completed": r.jobs_completed, "jobs_bought": r.jobs_bought,
                "upheld_against": r.disputes_upheld_against}

    # ================================================================ output

    def log(self, kind: str, **data: Any) -> None:
        doc = {"t": self.now.isoformat(), "kind": kind, **data}
        self._sim_log.write(json.dumps(doc, default=str) + "\n")
        self._sim_log.flush()
        if self.store:
            self.store.add_sim_event(doc)

    def summary(self) -> dict[str, Any]:
        pays = list(self.rail.payments.values())
        owner_pays = [p for p in pays if p.initiated_by != "bank"]
        crosstab: dict[str, Counter[str]] = {}
        for p in owner_pays:
            final = p.decision if not p.investigation_id or p.decision != "REJECTED" else "HELD->REJECTED"
            crosstab.setdefault(p.scheme or p.label, Counter())[final] += 1
        jobs = list(self.market.jobs.values())
        disputes = []
        for d in self.disputes.values():
            req, resp, t = d["request"], d.get("response") or {}, d["ground_truth"]
            disputes.append({"id": d["dispute_id"], "complainants": d["complainants"], "role": t.get("claimant_role"),
                             "type": req["dispute_type"], "payment_id": (req.get("payment") or {}).get("payment_id"),
                             "job_id": d.get("job_id"), "claim_valid": t.get("claim_valid"),
                             "status": d["status"], "decision": resp.get("decision"), "reason": resp.get("reason", ""),
                             "applied": d.get("applied", [])})
        end_money = self.rail.total_money()
        cash_in = self.rail.cash_brought_in()
        return {
            "run_id": self.cfg.run_id,
            "stop_reason": self.stop_reason,
            "db": {"backend": self.cfg.db, "database": self.store.database if self.store else None},
            "sim_time": {"start": self.cfg.start.isoformat(), "end": self.now.isoformat()},
            "actions": self.actions,
            "failed_actions": self.failed_actions,
            "actions_by_type": dict(self.action_counts),
            "actions_by_agent": dict(self.by_agent),
            "check_ins": {a.agent_id: a.wakes for a in self.agents.values()},
            "llm": dict(self.policy.usage),
            "payments": {
                "total": len(pays),
                "by_decision": dict(Counter(p.decision for p in pays)),
                "by_truth_and_outcome": {k: dict(v) for k, v in crosstab.items()},
                "faults": dict(Counter(p.fault for p in pays if p.fault)),
                "volume_approved_cents": sum(p.amount_cents for p in pays if p.decision == "APPROVED"),
            },
            "routine_purchases": self.routine.count,
            "compromises": self.compromises,
            "crime": {"cases": [{**c, "payments": len(c["payments"]),
                                 "by_pattern": dict(Counter(p["pattern"] for p in c["payments"])),
                                 "by_decision": dict(Counter(p["decision"] for p in c["payments"]))}
                                for c in self.crime.cases],
                      "thefts": self.crime.thefts, "dirty_share": round(self.crime.dirty_share(), 3)},
            "investigations": self.bank.investigations,
            "freezes": self.bank.freezes,
            "unfreezes": self.bank.unfreezes,
            "disputes": disputes,
            "jobs": {"requests": len(self.market.requests), **dict(Counter(j.status for j in jobs))},
            "money": {"start_cents": self.start_money, "cash_brought_in_cents": cash_in, "end_cents": end_money,
                      "conserved": end_money == self.start_money + cash_in},
            "balances": {a: {"start": self.start_balances[a], "end": self.rail.balance(a),
                             "status": self.rail.account_status(a), "role": self.agents[a].role}
                         for a in self.agents},
        }
