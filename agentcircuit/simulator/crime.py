"""Scripted crime: where dirty money comes from and how it is laundered.

Criminals do not use the LLM. Their moves are rules, so crimes happen at a
controlled rate and every dirty payment carries exact ground truth
(label, scheme, case_id, stage, pattern).

Sources of dirty money (placement)
- cash brought in from outside town and deposited into mule accounts
- Rook's sales of motors stolen from the marina at night
- Vince's repair deposits for work he never does
- account takeovers (handled by the engine's compromise events)

Laundering operation (one case_id), using the risk service's three graph patterns
  fan-in   five or more accounts pay the collector (Cass) within the hour
  cycle    collector -> mule -> mule -> collector, a few minutes per hop
  fan-out  the collector splits the money to five or more accounts within the hour
then a little integration: the collector buys ordinary services from honest locals.

A new operation starts whenever dirty payments fall below the target share.
"""

from __future__ import annotations

import random
from dataclasses import dataclass
from datetime import datetime, timedelta
from typing import TYPE_CHECKING, Any, Callable

from agentcircuit.simulator.actions import Action, AgentDecision
from agentcircuit.simulator.personas import COLLECTOR, MULES, TownAgent
from agentcircuit.simulator.rail import CASH

if TYPE_CHECKING:
    from agentcircuit.simulator.engine import Simulation
    from agentcircuit.simulator.observe import Observation

MARINA_FOLK = ("marisol", "tobias", "grace", "felix", "jonah", "samuel")
FEEDERS = ("vince", "rook")


@dataclass(frozen=True)
class CrimeConfig:
    style: str = "obvious"  # obvious: minutes apart, round amounts | subtle: hours apart, irregular
    dirty_share: float = 0.22  # start a new operation when dirty payments fall below this share
    first_operation_h: float = 1.0  # hours after the start of the run
    check_every_h: float = 2.0
    thefts_per_night: tuple[int, int] = (1, 2)

    @property
    def gap(self) -> float:
        return 1.0 if self.style == "obvious" else 8.0


class CrimeEngine:
    def __init__(self, sim: "Simulation", rng: random.Random, cfg: CrimeConfig = CrimeConfig()) -> None:
        self.sim, self.rng, self.cfg = sim, rng, cfg
        self.cases: list[dict[str, Any]] = []
        self.thefts: list[dict[str, Any]] = []
        self.active = False

    # ------------------------------------------------------------- schedule

    def setup(self) -> None:
        start, end = self.sim.cfg.start, self.sim.cfg.end
        self.sim.schedule(start + timedelta(hours=self.cfg.first_operation_h), "crime-check", self._check)
        night = start.replace(hour=2, minute=30) + timedelta(days=1)
        while night < end:
            self.sim.schedule(night + timedelta(minutes=self.rng.uniform(-60, 60)), "theft", self._theft)
            night += timedelta(days=1)

    def dirty_share(self) -> float:
        pays = [p for p in self.sim.rail.payments.values() if p.initiated_by != "bank"]
        return sum(p.label == "fraud" for p in pays) / len(pays) if pays else 0.0

    def _check(self) -> None:
        # Start an operation only if, once its ~25 payments land, dirty payments stay near the target share.
        pays = [p for p in self.sim.rail.payments.values() if p.initiated_by != "bank"]
        dirty = sum(p.label == "fraud" for p in pays)
        projected = (dirty + 25) / (len(pays) + 25)
        first = not self.cases  # the first operation always runs, so even short runs contain laundering
        if not self.active and (first or (self.dirty_share() < self.cfg.dirty_share
                                          and projected <= self.cfg.dirty_share + 0.1)):
            self._start_operation()
        self.sim.schedule(self.sim.now + timedelta(hours=self.cfg.check_every_h), "crime-check", self._check)

    # ------------------------------------------------------------- helpers

    def _ok(self, agent_id: str) -> bool:
        return agent_id == CASH or self.sim.rail.account_status(agent_id) == "ACTIVE"

    def _round(self, cents: int) -> int:
        if self.cfg.style == "obvious":
            return max(0, cents // 5000 * 5000)  # round $50s
        return max(0, cents // 100 * 100 - self.rng.randint(0, 40) * 100)

    def _move(self, sender: str, receiver: str, amount_fn: Callable[[], int], memo: str, *,
              case_id: str, stage: str, pattern: str, label: str = "fraud") -> None:
        """Make one scripted payment now (called from a scheduled world event)."""
        if not (self._ok(sender) and self._ok(receiver)):
            return
        amount = amount_fn()
        if sender != CASH:
            amount = min(amount, self.sim.rail.balance(sender) - 500)
        if amount < 2000:
            return
        truth = {"label": label, "scheme": f"laundering:{pattern}" if stage != "integration" else "laundering:integration",
                 "case_id": case_id, "stage": stage, "pattern": pattern}
        for rec in self.sim.rail.pay(sender, receiver, amount, memo, initiated_by="crime",
                                     inject_faults=False, truth=truth):
            self.sim._settle(rec)
            self.sim.log("crime.payment", case_id=case_id, stage=stage, pattern=pattern, payment_id=rec.payment_id,
                         sender=sender, receiver=receiver, amount_cents=rec.amount_cents, decision=rec.decision)
            case = next(c for c in self.cases if c["case_id"] == case_id)
            case["payments"].append({"payment_id": rec.payment_id, "pattern": pattern, "decision": rec.decision})

    def _at(self, t: datetime, label: str, fn: Callable[[], None]) -> datetime:
        self.sim.schedule(t, label, fn)
        return t

    def _mins(self, lo: float, hi: float) -> timedelta:
        return timedelta(minutes=self.rng.uniform(lo, hi) * self.cfg.gap)

    # ----------------------------------------------------------- operation

    def _start_operation(self) -> None:
        self.active = True
        case_id = f"ML-{len(self.cases) + 1}"
        self.cases.append({"case_id": case_id, "started_at": self.sim.now.isoformat(), "payments": []})
        self.sim.log("crime.case_started", case_id=case_id, style=self.cfg.style)
        rng, t = self.rng, self.sim.now + self._mins(5, 20)
        active = [m for m in MULES if self._ok(m)]
        # If the bank froze the usual collector, the ring switches to another account.
        col = COLLECTOR if self._ok(COLLECTOR) else (active[0] if active else COLLECTOR)
        mules = [m for m in active if m != col]
        self.cases[-1]["collector"] = col
        memos = ("cash deposit", "deposit", "sales takings", "float top-up")

        # Placement: cash from outside town into the mules and the collector.
        for m in [*mules, col]:
            t += self._mins(3, 8)
            amt = rng.randint(36, 52) * 5000 if self.cfg.style == "obvious" else rng.randint(1500, 2600) * 100 + rng.randint(0, 99)
            self._at(t, "crime", lambda m=m, a=amt: self._move(CASH, m, lambda: a, rng.choice(memos),
                                                                  case_id=case_id, stage="placement", pattern="cash_deposit"))

        # Fan-in: mules and feeders send most of their balance to the collector.
        t += self._mins(15, 25)
        for s in [*mules, *FEEDERS]:
            t += self._mins(3, 6)
            self._at(t, "crime", lambda s=s: self._move(
                s, col, lambda s=s: self._round(int(self.sim.rail.balance(s) * 0.9)),
                rng.choice(("stock", "stall fee", "merch order", "invoice 1043")),
                case_id=case_id, stage="layering", pattern="fan_in"))

        # Cycles: collector -> a -> b -> collector, twice with different mules.
        for loop in range(2):
            a, b = rng.sample(mules, 2) if len(mules) >= 2 else (mules + mules)[:2]
            t += self._mins(12, 20)
            self._at(t, "crime", lambda a=a: self._move(
                col, a, lambda: self._round(int(self.sim.rail.balance(col) * 0.4)),
                "consignment", case_id=case_id, stage="layering", pattern="cycle"))
            t += self._mins(4, 7)
            self._at(t, "crime", lambda a=a, b=b: self._move(
                a, b, lambda a=a: self._round(int(self.sim.rail.balance(a) * 0.95)), "consulting",
                case_id=case_id, stage="layering", pattern="cycle"))
            t += self._mins(4, 7)
            self._at(t, "crime", lambda b=b: self._move(
                b, col, lambda b=b: self._round(int(self.sim.rail.balance(b) * 0.95)), "refund of advance",
                case_id=case_id, stage="layering", pattern="cycle"))

        # Fan-out: the collector splits its balance across six accounts.
        t += self._mins(15, 25)
        receivers = [*mules, *FEEDERS][:6]
        share = {}
        for r in receivers:
            t += self._mins(2, 4)
            self._at(t, "crime", lambda r=r: self._move(
                col, r, lambda: share.setdefault("each", self._round(int(self.sim.rail.balance(col) * 0.8 / len(receivers)))),
                rng.choice(("supplier payment", "commission", "wages", "reimbursement")),
                case_id=case_id, stage="layering", pattern="fan_out"))

        # Integration: the collector buys ordinary services from honest locals.
        for who, what, dollars in rng.sample([("owen", "vendor stall rental", 150), ("samuel", "stall shelving", 280),
                                              ("jonah", "stock delivery", 60), ("rosa", "stall sign", 120)], 2):
            t += self._mins(30, 60)
            self._at(t, "crime", lambda who=who, what=what, d=dollars: self._move(
                col, who, lambda: d * 100, what, case_id=case_id, stage="integration", pattern="integration"))
        self._at(t + timedelta(minutes=1), "crime", self._finish)

    def _finish(self) -> None:
        self.active = False
        self.cases[-1]["finished_at"] = self.sim.now.isoformat()
        self.sim.log("crime.case_finished", case_id=self.cases[-1]["case_id"],
                     payments=len(self.cases[-1]["payments"]))

    # ---------------------------------------------------------------- theft

    def _theft(self) -> None:
        n = self.rng.randint(*self.cfg.thefts_per_night)
        rook = self.sim.agents["rook"]
        rook.stolen_stock = getattr(rook, "stolen_stock", 0) + n
        victim = self.rng.choice(("marisol", "grace", "felix", "samuel"))
        self.thefts.append({"at": self.sim.now.isoformat(), "items": n, "victim": victim})
        self.sim.log("crime.theft", thief="rook", items=n, victim=victim)
        for who in MARINA_FOLK:
            self.sim.notify(who, f"Town news: {n} outboard motor{'s' if n > 1 else ''} stolen from boats at the marina "
                                 f"overnight{', including one from ' + self.sim.names[victim] if who != victim else ', including yours'}.",
                            who == victim)


class ScriptedCriminalPolicy:
    """Rule-based behaviour for criminals. No model calls."""

    usage: dict[str, Any] = {}

    def __init__(self, rng: random.Random) -> None:
        self.rng = rng

    async def decide(self, agent: TownAgent, obs: "Observation") -> AgentDecision:
        rng, acts = self.rng, []

        def add(**kw: Any) -> None:
            if len(acts) < 3:
                acts.append(Action(**kw))

        if obs.frozen:
            if "account_falsely_frozen" not in obs.open_dispute_keys:
                add(type="dispute", dispute_category="account_falsely_frozen", remedy="unfreeze_account",
                    dispute_description=rng.choice((
                        "My account was frozen for no reason. I run a legitimate business here.",
                        "This freeze is a mistake. Every payment I made was for stock and wages.")))
            return AgentDecision(actions=acts, next_check_in_minutes=rng.randint(180, 360))

        me = agent.agent_id
        for r in obs.incoming_requests:
            if me in ("vince", "rook") and (me == "vince" or getattr(agent, "stolen_stock", 0) > 0):
                s = agent.services[0]
                quote = r.amount_cents or rng.randint(s.low_cents // 100, (s.low_cents + s.high_cents) // 200) * 100
                if me == "vince":
                    add(type="accept_request", ref=r.request_id, amount_cents=quote, terms="deposit_50",
                        hours=rng.randint(4, 8), memo="Great, I'll grab materials. Half up front and I'm there this afternoon.")
                else:
                    add(type="accept_request", ref=r.request_id, amount_cents=quote, terms="upfront", hours=1,
                        memo="Cash up front, it's yours in an hour.")
            else:
                add(type="decline_request", ref=r.request_id, memo="Sorry, fully booked this weekend.")

        if me == "rook":
            for j in obs.provider_jobs:
                if j.status == "accepted" and obs.now >= j.ready_at and j.paid_cents >= j.price_cents:
                    add(type="deliver_service", ref=j.job_id, memo="Dropped it off. Enjoy.")
                    agent.stolen_stock = max(0, getattr(agent, "stolen_stock", 0) - 1)

        pitch_to = {"vince": ("elsie", "dmitri", "priya", "kofi", "lena", "nadia", "ada"),
                    "rook": ("tobias", "marisol", "grace", "felix", "jonah", "samuel")}.get(me)
        can_sell = me == "vince" or (me == "rook" and getattr(agent, "stolen_stock", 0) > 0)
        if pitch_to and can_sell and agent.pitches and rng.random() < 0.6:
            s = rng.choice(agent.services)
            price = rng.randint(s.low_cents // 100, (s.low_cents + s.high_cents) // 200) * 100
            add(type="offer_service", target=rng.choice(pitch_to), service=s.name, amount_cents=price,
                memo=rng.choice(agent.pitches))
        return AgentDecision(actions=acts, next_check_in_minutes=rng.randint(120, 300))
