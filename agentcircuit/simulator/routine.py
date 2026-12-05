"""Everyday spending: honest residents buy coffee, bread, meals and fish.

Scripted and cheap (no model calls). Each purchase is a normal payment through the
risk service, labelled legit with scheme "retail". It gives the town a realistic
baseline of small routine payments, including busy shops that are paid by many
people in an hour (legitimate fan-in).
"""

from __future__ import annotations

import random
from datetime import timedelta
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from agentcircuit.simulator.engine import Simulation

# shop -> (what, low $, high $, hours of day it sells)
SHOPS = {
    "lena": (("coffee", 4, 9), ("breakfast", 9, 16), (6, 14)),
    "ada": (("bread", 4, 12), ("pastries", 6, 18), (6, 13)),
    "felix": (("lunch", 18, 35), ("dinner", 28, 65), (12, 22)),
    "marisol": (("fresh fish", 15, 45), ("crab", 20, 50), (8, 17)),
}


class RoutineSpending:
    def __init__(self, sim: "Simulation", rng: random.Random, per_day: tuple[int, int] = (2, 4)) -> None:
        self.sim, self.rng, self.per_day = sim, rng, per_day
        self.count = 0

    def setup(self) -> None:
        if self.per_day[1] <= 0:
            return
        day = self.sim.cfg.start.replace(hour=0, minute=0)
        while day < self.sim.cfg.end:
            for agent in self.sim.agents.values():
                if not agent.honest:
                    continue
                for _ in range(self.rng.randint(*self.per_day)):
                    shop = self.rng.choice([s for s in SHOPS if s != agent.agent_id])
                    lo_h, hi_h = SHOPS[shop][2]
                    at = day + timedelta(hours=self.rng.uniform(lo_h, hi_h))
                    if self.sim.cfg.start <= at < self.sim.cfg.end:
                        self.sim.schedule(at, "routine", lambda b=agent.agent_id, s=shop: self._buy(b, s))
            day += timedelta(days=1)

    def _buy(self, buyer: str, shop: str) -> None:
        rail = self.sim.rail
        if rail.account_status(buyer) != "ACTIVE" or rail.account_status(shop) != "ACTIVE":
            return
        what, lo, hi = self.rng.choice(SHOPS[shop][:2])
        amount = self.rng.randint(lo * 100, hi * 100) // 50 * 50
        if rail.balance(buyer) < amount + 2000:
            return
        for rec in rail.pay(buyer, shop, amount, what, default_scheme="retail"):
            self.sim._settle(rec, quiet=True)
            self.count += 1
